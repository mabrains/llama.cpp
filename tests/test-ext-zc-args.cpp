// tools/optimizer P2-T20: -lm zero-copy on the command line, in LLAMA_ARG_LOAD_MODE and in the help, and the other
// -lm values through the wrapped handler (built only with LLAMA_EXT_ZERO_COPY)
#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)
#    include "arg.h"
#    include "common.h"
#    include "llama.h"

#    include <algorithm>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <string>
#    include <vector>

static int g_fail = 0;
#    define CHECK(c)                                                              \
        do {                                                                      \
            if (!(c)) {                                                           \
                std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
                g_fail++;                                                         \
            }                                                                     \
        } while (0)

static bool parse(std::vector<std::string> args, common_params & params) {
    args.insert(args.begin(), { "test-ext-zc-args", "-m", "model.gguf" });  // parse only: the file is never opened
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }
    return common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_COMMON);
}

int main() {
    unsetenv("LLAMA_ARG_LOAD_MODE");

    // the new value, and every upstream value through the wrapper
    const std::vector<std::pair<std::string, llama_load_mode>> modes = {
        { "zero-copy",  LLAMA_LOAD_MODE_ZERO_COPY  },
        { "auto",       LLAMA_LOAD_MODE_AUTO       },
        { "none",       LLAMA_LOAD_MODE_NONE       },
        { "mmap",       LLAMA_LOAD_MODE_MMAP       },
        { "mlock",      LLAMA_LOAD_MODE_MLOCK      },
        { "mmap+mlock", LLAMA_LOAD_MODE_MMAP_MLOCK },
        { "dio",        LLAMA_LOAD_MODE_DIRECT_IO  },
    };
    for (const auto & m : modes) {
        common_params p;
        CHECK(parse({ "-lm", m.first }, p));
        CHECK(p.load_mode == m.second);
        common_params q;
        CHECK(parse({ "--load-mode", m.first }, q));
        CHECK(q.load_mode == m.second);
    }
    {
        common_params p;
        CHECK(!parse({ "-lm", "zero-copy-x" }, p));
        CHECK(!parse({ "-lm", "" }, p));
    }

    // environment
    {
        setenv("LLAMA_ARG_LOAD_MODE", "zero-copy", 1);
        common_params p;
        CHECK(parse({}, p));
        CHECK(p.load_mode == LLAMA_LOAD_MODE_ZERO_COPY);
        setenv("LLAMA_ARG_LOAD_MODE", "mmap", 1);
        common_params q;
        CHECK(parse({}, q));
        CHECK(q.load_mode == LLAMA_LOAD_MODE_MMAP);
        common_params r;  // the command line wins over the environment
        CHECK(parse({ "-lm", "zero-copy" }, r));
        CHECK(r.load_mode == LLAMA_LOAD_MODE_ZERO_COPY);
        unsetenv("LLAMA_ARG_LOAD_MODE");
    }

    // help: the zero-copy lines come before the "(env: ...)" line
    {
        common_params p;
        auto          ctx   = common_params_parser_init(p, LLAMA_EXAMPLE_COMMON);
        int           found = 0;
        for (const auto & opt : ctx.options) {
            if (std::find_if(opt.args.begin(), opt.args.end(),
                             [](const char * a) { return !std::strcmp(a, "--load-mode"); }) == opt.args.end()) {
                continue;
            }
            found++;
            const size_t zc  = opt.help.find("- zero-copy:");
            const size_t env = opt.help.find("(env: LLAMA_ARG_LOAD_MODE)");
            CHECK(zc != std::string::npos);
            CHECK(env != std::string::npos);
            CHECK(zc < env);
        }
        CHECK(found == 1);
    }

    // the public names
    CHECK(!std::strcmp(llama_load_mode_name(LLAMA_LOAD_MODE_ZERO_COPY), "zero-copy"));
    CHECK(llama_load_mode_from_str("zero-copy") == LLAMA_LOAD_MODE_ZERO_COPY);
    CHECK(llama_load_mode_from_str("mmap") == LLAMA_LOAD_MODE_MMAP);

    std::printf(g_fail ? "FAILED (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
