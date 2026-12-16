#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)

#    include "llama-zc-load.h"

#    include "llama-impl.h"
#    include "llama-mmap.h"
#    include "llama-model-loader.h"

#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>

#    include <algorithm>
#    include <cerrno>
#    include <cstdlib>
#    include <cstring>
#    include <initializer_list>
#    include <stdexcept>

namespace {

using zc_ranges = std::vector<std::pair<size_t, size_t>>;  // [first, last) byte ranges of a file

bool zc_env_in(const char * v, std::initializer_list<const char *> names) {
    for (const char * n : names) {
        if (!std::strcmp(v, n)) {
            return true;
        }
    }
    return false;
}

// sorted, merged copy of r (ranges that touch are merged)
zc_ranges zc_merge(zc_ranges r) {
    std::sort(r.begin(), r.end());
    zc_ranges res;
    for (const auto & x : r) {
        if (!res.empty() && x.first <= res.back().second) {
            res.back().second = std::max(res.back().second, x.second);
        } else {
            res.push_back(x);
        }
    }
    return res;
}

// a minus sub, both sorted and non-overlapping
zc_ranges zc_subtract(const zc_ranges & a, const zc_ranges & sub) {
    zc_ranges res;
    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.second <= cur || y.first >= x.second) {
                continue;
            }
            if (y.first > cur) {
                res.emplace_back(cur, y.first);
            }
            cur = std::max(cur, y.second);
        }
        if (cur < x.second) {
            res.emplace_back(cur, x.second);
        }
    }
    return res;
}

// the contexts that -lm mmap wraps in host-pointer buffers (the condition of llama_model_base::load_tensors)
bool zc_ctx_eligible(ggml_backend_buffer_type_t buft, bool lazy, ggml_context * ctx) {
    if (lazy || ctx == nullptr || ggml_get_first_tensor(ctx) == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) {
            return false;
        }
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.caps.buffer_from_host_ptr && buft == ggml_backend_dev_buffer_type(dev);
}

const char * zc_kind_name(llama_zc_kind kind) {
    return kind == LLAMA_ZC_UDMABUF ? "udmabuf" : "anon";
}

}  // namespace

std::shared_ptr<llama_zc_load> llama_zc_load::create() {
    const char * e = std::getenv("LLAMA_EXT_ZERO_COPY");
    if (e && zc_env_in(e, { "0", "off", "false" })) {
        LLAMA_LOG_INFO("llama_zc: -lm zero-copy is switched off (LLAMA_EXT_ZERO_COPY=%s): loading as mmap\n", e);
        return nullptr;
    }
    if (e && !zc_env_in(e, { "1", "on", "true", "auto" })) {
        LLAMA_LOG_WARN("llama_zc: unknown LLAMA_EXT_ZERO_COPY=%s, treated as auto\n", e);
    }

    config cfg;
    if (const char * v = std::getenv("LLAMA_EXT_ZC_SCOPE")) {
        if (!std::strcmp(v, "experts")) {
            cfg.experts_only = true;
        } else if (std::strcmp(v, "host") != 0) {
            LLAMA_LOG_WARN("llama_zc: unknown LLAMA_EXT_ZC_SCOPE=%s, using host\n", v);
        }
    }
    if (const char * v = std::getenv("LLAMA_EXT_ZC_KIND")) {
        if (!std::strcmp(v, "udmabuf")) {
            cfg.kind = LLAMA_ZC_UDMABUF;
        } else if (std::strcmp(v, "anon") != 0 && std::strcmp(v, "auto") != 0) {
            LLAMA_LOG_WARN("llama_zc: unknown LLAMA_EXT_ZC_KIND=%s, using anon\n", v);
        }
    }
    if (const char * v = std::getenv("LLAMA_EXT_ZC_REGION_MIB")) {
        char * end                   = nullptr;
        errno                        = 0;
        const unsigned long long mib = std::strtoull(v, &end, 10);
        if (end == v || *end != '\0' || errno != 0 || mib > (SIZE_MAX >> 20)) {
            LLAMA_LOG_WARN("llama_zc: invalid LLAMA_EXT_ZC_REGION_MIB=%s, regions are not limited\n", v);
        } else {
            cfg.region_max = (size_t) mib << 20;
        }
    }
    if (const char * v = std::getenv("LLAMA_EXT_ZC_DIRECT")) {
        if (zc_env_in(v, { "0", "off", "false" })) {
            cfg.direct = false;
        } else if (!zc_env_in(v, { "1", "on", "true" })) {
            LLAMA_LOG_WARN("llama_zc: unknown LLAMA_EXT_ZC_DIRECT=%s, using O_DIRECT\n", v);
        }
    }
    if (const char * v = std::getenv("LLAMA_EXT_ZC_RAM_RESERVE_MIB")) {
        char * end                   = nullptr;
        errno                        = 0;
        const unsigned long long mib = std::strtoull(v, &end, 10);
        if (end == v || *end != '\0' || errno != 0 || mib > (UINT64_MAX >> 20)) {
            LLAMA_LOG_WARN("llama_zc: invalid LLAMA_EXT_ZC_RAM_RESERVE_MIB=%s, no reserve\n", v);
        } else {
            cfg.ram_reserve = (uint64_t) mib << 20;
        }
    }
    if (const char * v = std::getenv("LLAMA_EXT_ZC_SKIP_RAM_CHECK")) {
        if (zc_env_in(v, { "1", "on", "true" })) {
            cfg.skip_ram = true;
        } else if (!zc_env_in(v, { "0", "off", "false" })) {
            LLAMA_LOG_WARN("llama_zc: unknown LLAMA_EXT_ZC_SKIP_RAM_CHECK=%s, the RAM check stays on\n", v);
        }
    }

    LLAMA_LOG_INFO(
        "llama_zc: zero-copy load: scope=%s kind=%s region_max=%zu MiB direct=%d ram_reserve=%llu MiB "
        "ram_check=%s\n",
        cfg.experts_only ? "experts" : "host", zc_kind_name(cfg.kind), cfg.region_max >> 20, cfg.direct ? 1 : 0,
        (unsigned long long) (cfg.ram_reserve >> 20), cfg.skip_ram ? "skipped" : "on");
    return std::make_shared<llama_zc_load>(cfg);
}

bool llama_zc_load::plan(const llama_model_loader & ml) {
    spans.clear();
    span_of.clear();
    n_shared = 0;

    // read each file through the loader's own descriptor: the inode that was parsed and is mapped (also for a FILE *
    // load, whose path() is not a file name, and when the path is replaced during the load)
    read_path.assign(ml.files.size(), std::string());
    align.assign(ml.files.size(), 1);
    for (size_t i = 0; i < ml.files.size(); ++i) {
        const std::string rp = "/proc/self/fd/" + std::to_string(ml.files[i]->file_id());
        const int         fd = open(rp.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            LLAMA_LOG_WARN("llama_zc: file %zu (%s): cannot reopen it as %s (%s): its weights stay mapped\n", i,
                           ml.files[i]->path(), rp.c_str(), std::strerror(errno));
            continue;
        }
        close(fd);
        read_path[i] = rp;
        align[i]     = llama_zc_direct_align(rp);
    }

    // a weight held by more than one context stays mapped: a region would be a second copy, and the other context
    // (a duplicated tensor, a lazy context) may still read the mapping
    std::unordered_map<const void *, int> n_ctx_of;
    for (const auto & it : ml.ctx_map) {
        ggml_context * ctx = it.second.get();
        for (ggml_tensor * t = ctx ? ggml_get_first_tensor(ctx) : nullptr; t; t = ggml_get_next_tensor(ctx, t)) {
            if (const auto * w = ml.get_weight(ggml_get_name(t))) {
                n_ctx_of[w]++;
            }
        }
    }

    struct cand {
        size_t              offs;
        size_t              end;
        const ggml_tensor * t;
        ggml_context *      ctx;
    };

    std::vector<std::vector<cand>> by_file(ml.files.size());
    for (const auto & it : ml.ctx_map) {
        ggml_context * ctx = it.second.get();
        if (!zc_ctx_eligible(it.first.buft, it.first.lazy, ctx)) {
            continue;
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            const auto * w = ml.get_weight(ggml_get_name(t));
            if (!w || w->idx >= by_file.size() || read_path[w->idx].empty()) {
                continue;
            }
            if (cfg.experts_only && expert_names.count(ggml_get_name(t)) == 0) {
                continue;
            }
            if (n_ctx_of[w] > 1) {
                n_shared++;
                continue;
            }
            by_file[w->idx].push_back({ w->offs, w->offs + ggml_nbytes(t), t, ctx });
        }
    }

    // the start of every tensor of each file: a span never crosses a tensor that is not in it
    std::vector<std::vector<size_t>> starts(ml.files.size());
    for (const auto & it : ml.weights_map) {
        if (it.second.idx < starts.size()) {
            starts[it.second.idx].push_back(it.second.offs);
        }
    }

    size_t total = 0;
    for (uint32_t idx = 0; idx < by_file.size(); ++idx) {
        auto & cs = by_file[idx];
        auto & st = starts[idx];
        std::sort(cs.begin(), cs.end(), [](const cand & a, const cand & b) { return a.offs < b.offs; });
        std::sort(st.begin(), st.end());

        // largest span: the configured limit, and for udmabuf the module limit minus the placement slack
        size_t cap = cfg.region_max;
        if (cfg.kind == LLAMA_ZC_UDMABUF) {
            const size_t lim   = llama_zc_udmabuf_limit();
            const size_t slack = align[idx] + llama_zc_page_size();
            if (lim > slack) {
                cap = cap ? std::min(cap, lim - slack) : lim - slack;
            }
        }

        for (size_t i = 0; i < cs.size(); ++i) {
            const cand & c    = cs[i];
            bool         join = false;
            if (i > 0 && !spans.empty()) {
                const span & s    = spans.back();
                const auto   next = std::upper_bound(st.begin(), st.end(), cs[i - 1].offs);
                join              = s.idx == idx && s.ctx == c.ctx && next != st.end() && *next == c.offs &&
                       (cap == 0 || c.end - s.first <= cap);
            }
            if (!join) {
                span s;
                s.idx   = idx;
                s.first = c.offs;
                s.last  = c.end;
                s.ctx   = c.ctx;
                spans.push_back(std::move(s));
            }
            span & s = spans.back();
            s.last   = std::max(s.last, c.end);
            s.n_tensors++;
            span_of[c.t] = (int) spans.size() - 1;
        }
    }
    // the memory the regions take: span + placement slack, whole pages
    const size_t page = llama_zc_page_size();
    uint64_t     need = 0;
    for (const auto & s : spans) {
        total += s.last - s.first;
        need += (s.last - s.first + align[s.idx] + page - 1) / page * page;
    }

    LLAMA_LOG_INFO("llama_zc: %zu region spans, %.2f MiB, %d weights left mapped (held by more than one context)\n",
                   spans.size(), total / 1048576.0, n_shared);
    if (spans.empty()) {
        return true;
    }

    // regions are anonymous memory that is never dropped: refuse what does not fit, rather than an OOM kill mid-load
    const llama_zc_ram_room room = llama_zc_read_ram_room();
    if (llama_zc_ram_fits(need, room, cfg.ram_reserve)) {
        LLAMA_LOG_INFO("llama_zc: regions %.2f MiB + reserve %.2f MiB fit the RAM room (%s)\n", need / 1048576.0,
                       cfg.ram_reserve / 1048576.0, room.detail.empty() ? "unknown" : room.detail.c_str());
        return true;
    }
    if (cfg.skip_ram) {
        LLAMA_LOG_WARN(
            "llama_zc: regions %.2f MiB + reserve %.2f MiB exceed the RAM room %.2f MiB (%s), check skipped "
            "(LLAMA_EXT_ZC_SKIP_RAM_CHECK): using regions anyway (%s)\n",
            need / 1048576.0, cfg.ram_reserve / 1048576.0, room.bytes / 1048576.0, room.source.c_str(),
            room.detail.c_str());
        return true;
    }
    LLAMA_LOG_WARN(
        "llama_zc: regions %.2f MiB + reserve %.2f MiB do not fit the RAM room %.2f MiB (%s): loading as mmap "
        "(load_mode = mmap); LLAMA_EXT_ZC_SKIP_RAM_CHECK=1 overrides (%s)\n",
        need / 1048576.0, cfg.ram_reserve / 1048576.0, room.bytes / 1048576.0, room.source.c_str(),
        room.detail.c_str());
    spans.clear();
    span_of.clear();
    return false;
}

std::unique_ptr<llama_mmap> llama_zc_load::map_file(const llama_model_loader & ml,
                                                    uint32_t                   idx,
                                                    bool                       prefetch,
                                                    bool                       numa) const {
    llama_file * file        = ml.files.at(idx).get();
    const auto & lazy_ranges = ml.lazy.for_file(idx);

    // no MAP_POPULATE: it would read the region spans into the page cache
    auto mapping = std::make_unique<llama_mmap>(file, /*prefetch =*/0, numa, lazy_ranges);
    if (!prefetch || numa) {
        return mapping;
    }

    zc_ranges skip(lazy_ranges.begin(), lazy_ranges.end());
    for (const auto & s : spans) {
        if (s.idx == idx) {
            skip.emplace_back(s.first, s.last);
        }
    }
    skip = zc_merge(std::move(skip));

    const size_t page     = llama_zc_page_size();
    const size_t size     = file->size();
    auto         willneed = [&](size_t beg, size_t end) {
        beg = beg / page * page;
        end = std::min((end + page - 1) / page * page, size);
        if (beg < end && posix_madvise((char *) mapping->addr() + beg, end - beg, POSIX_MADV_WILLNEED)) {
            LLAMA_LOG_WARN("llama_zc: posix_madvise(.., POSIX_MADV_WILLNEED) failed: %s\n", strerror(errno));
        }
    };
    size_t pos = 0;
    for (const auto & r : skip) {
        if (r.first > pos) {
            willneed(pos, r.first);
        }
        pos = std::max(pos, r.second);
    }
    if (pos < size) {
        willneed(pos, size);
    }
    return mapping;
}

void llama_zc_load::add_buffers(const llama_model_loader &             ml,
                                ggml_context *                         ctx,
                                uint32_t                               idx,
                                ggml_backend_dev_t                     dev,
                                size_t                                 max_tensor_size,
                                std::vector<ggml_backend_buffer_ptr> & bufs) {
    // one region per span of this context: placed so that each tensor's address and file offset are congruent
    // modulo the O_DIRECT alignment, and sized span + alignment for that placement
    for (auto & s : spans) {
        if (s.ctx != ctx || s.idx != idx || s.region >= 0) {
            continue;
        }
        const size_t len  = s.last - s.first;
        const size_t a    = idx < align.size() ? align[idx] : 1;
        const size_t size = len + a;

        std::string                      err;
        std::unique_ptr<llama_zc_region> r;
        if (cfg.kind == LLAMA_ZC_UDMABUF) {
            r.reset(llama_zc_region::create(size, LLAMA_ZC_UDMABUF, err));
            if (!r) {
                s.fallback = err;
            }
        }
        if (!r) {
            r.reset(llama_zc_region::create(size, LLAMA_ZC_ANON, err));
            if (!r) {
                throw std::runtime_error(
                    format("llama_zc: cannot create a region of %zu bytes: %s", size, err.c_str()));
            }
        }

        s.region_off = llama_zc_region::place(r->ptr(), s.first, a);
        ggml_backend_buffer_t buf =
            ggml_backend_dev_buffer_from_host_ptr(dev, (uint8_t *) r->ptr() + s.region_off, len, max_tensor_size);
        if (buf == nullptr) {
            throw std::runtime_error(
                format("llama_zc: %s cannot wrap a region of %zu bytes", ggml_backend_dev_name(dev), len));
        }
        bufs.emplace_back(buf);
        s.region = (int) regions.size();
        regions.push_back(std::move(r));
    }

    // the other tensors of ctx in this file stay mapped, as with -lm mmap
    // (llama_model_loader::get_mapping_ranges, without the tensors that got a region)
    std::unordered_set<const void *> own;
    zc_ranges                        own_ranges;
    zc_ranges                        other;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const auto * w = ml.get_weight(ggml_get_name(t));
        if (!w || w->idx != idx) {
            continue;
        }
        own.insert(w);
        const auto it = span_of.find(t);
        if (it != span_of.end() && spans[it->second].region >= 0) {
            continue;
        }
        own_ranges.emplace_back(w->offs, w->offs + ggml_nbytes(t));
    }
    for (const auto & it : ml.ctx_map) {
        ggml_context * oc = it.second.get();
        if (!oc || oc == ctx) {
            continue;
        }
        for (ggml_tensor * t = ggml_get_first_tensor(oc); t; t = ggml_get_next_tensor(oc, t)) {
            const auto * w = ml.get_weight(ggml_get_name(t));
            if (!w || w->idx != idx || own.count(w)) {
                continue;
            }
            other.emplace_back(w->offs, w->offs + ggml_nbytes(t));
        }
    }

    uint8_t * addr = (uint8_t *) ml.mappings.at(idx)->addr();
    for (const auto & r : zc_subtract(zc_merge(std::move(own_ranges)), zc_merge(std::move(other)))) {
        ggml_backend_buffer_t buf =
            ggml_backend_dev_buffer_from_host_ptr(dev, addr + r.first, r.second - r.first, max_tensor_size);
        if (buf == nullptr) {
            throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_dev_name(dev)));
        }
        bufs.emplace_back(buf);
    }
}

uint8_t * llama_zc_load::fill(const llama_model_loader & ml, const ggml_tensor * t, uint32_t idx, size_t offs) {
    const auto it = span_of.find(t);
    if (it == span_of.end()) {
        return nullptr;
    }
    span & s = spans[it->second];
    if (s.region < 0 || s.idx != idx || offs < s.first || offs + ggml_nbytes(t) > s.last) {
        return nullptr;
    }

    llama_zc_region &   r    = *regions[s.region];
    const size_t        n    = ggml_nbytes(t);
    const size_t        roff = s.region_off + (offs - s.first);
    const std::string & path = read_path.at(idx);  // the loader's own file (plan)
    GGML_UNUSED(ml);

    std::string err;
    bool        used_direct = false;
    if (!r.fill_from_file(path, offs, n, cfg.direct, err, roff, &used_direct)) {
        throw std::runtime_error(
            format("llama_zc: reading tensor '%s' into its region: %s", ggml_get_name(t), err.c_str()));
    }
    if (!cfg.direct) {
        // buffered reads leave the file's pages cached: drop them, the region holds the only copy
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            posix_fadvise(fd, (off_t) offs, (off_t) n, POSIX_FADV_DONTNEED);
            close(fd);
        }
    }

    s.bytes += n;
    if (cfg.direct) {
        // the part fill_from_file reads with O_DIRECT: from the first alignment boundary, whole alignment units
        const size_t a    = align[idx];
        const size_t head = (a - offs % a) % a;
        const size_t mid  = n > head ? (n - head) / a * a : 0;
        s.direct_expected += mid;
        if (used_direct) {
            s.direct_bytes += mid;
        }
    }
    return (uint8_t *) r.ptr() + roff;
}

void llama_zc_load::finish(const llama_model_loader & ml) {
    if (finished) {
        return;
    }
    finished = true;

    size_t bytes      = 0;
    size_t direct     = 0;
    size_t expected   = 0;
    int    n_regions  = 0;
    int    n_fallback = 0;
    int    n_buffered = 0;
    for (const auto & s : spans) {
        if (s.region < 0) {
            continue;
        }
        // nothing reads these bytes through the mapping any more (page-aligned inward, shared pages stay mapped)
        ml.mappings.at(s.idx)->unmap_fragment(s.first, s.last);

        const llama_zc_region & r           = *regions[s.region];
        const bool              used_direct = s.direct_expected > 0 && s.direct_bytes == s.direct_expected;
        LLAMA_LOG_INFO(
            "llama_zc: region %d: %s, %.2f MiB, file %u [%zu, %zu), %d tensors, O_DIRECT %zu of %zu bytes, "
            "used_direct=%d%s%s\n",
            s.region, zc_kind_name(r.kind()), r.size() / 1048576.0, s.idx, s.first, s.last, s.n_tensors, s.direct_bytes,
            s.direct_expected, used_direct ? 1 : 0, s.fallback.empty() ? "" : ", udmabuf failed: ", s.fallback.c_str());
        n_regions++;
        bytes += s.bytes;
        direct += s.direct_bytes;
        expected += s.direct_expected;
        n_fallback += s.fallback.empty() ? 0 : 1;
        n_buffered += (cfg.direct && s.direct_expected > 0 && !used_direct) ? 1 : 0;

        // the weights are read-only from here on, as they are in the mapping
        if (mprotect(r.ptr(), r.size(), PROT_READ) != 0) {
            LLAMA_LOG_WARN("llama_zc: region %d: mprotect(PROT_READ) failed: %s\n", s.region, std::strerror(errno));
        }
    }
    if (cfg.kind == LLAMA_ZC_UDMABUF && n_fallback > 0) {
        LLAMA_LOG_WARN(
            "llama_zc: %d of %d regions are anonymous, not udmabuf (larger than the udmabuf limit or "
            "/dev/udmabuf failed; the reasons are in the region lines)\n",
            n_fallback, n_regions);
    }
    LLAMA_LOG_INFO(
        "llama_zc: %d regions, %.2f MiB of weights, O_DIRECT %.2f of %.2f MiB, %d regions not read with "
        "O_DIRECT, %d udmabuf fallbacks, %d weights left mapped\n",
        n_regions, bytes / 1048576.0, direct / 1048576.0, expected / 1048576.0, n_buffered, n_fallback, n_shared);
}

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
