// tools/optimizer layer B (LLAMA_EXT_MODEL_TUNE): "env.NAME = value" keys in --models-preset INI files.
// GGML_*, CUDA_* and LLAMA_EXT_* names are accepted per preset; any other name is rejected with a clear error.
// The INI file is written to the system temp directory (TMPDIR) and removed again. Built only when the switch is ON.

#ifdef LLAMA_EXT_MODEL_TUNE

#    include "preset.h"

#    include <cstdio>
#    include <cstring>
#    include <filesystem>
#    include <fstream>
#    include <string>

#    undef NDEBUG
#    include <cassert>

static common_presets load(const std::filesystem::path & path, const std::string & body) {
    {
        std::ofstream f(path);
        f << body;
    }
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    common_preset         global;
    return ctx.load_from_ini(path, global);
}

int main(void) {
    const auto path = std::filesystem::temp_directory_path() / "test-ext-preset-env.ini";

    auto         presets = load(path, "[m]\nenv.GGML_CUDA_X = 0\nenv.CUDA_Y = 1\nenv.LLAMA_EXT_TUNE_TABLE = 0\n");
    const auto & env     = presets.at("m").env;
    assert(env.at("GGML_CUDA_X") == "0");
    assert(env.at("CUDA_Y") == "1");
    assert(env.at("LLAMA_EXT_TUNE_TABLE") == "0");

    bool rejected = false;
    try {
        load(path, "[m]\nenv.HOME = /x\n");
    } catch (const std::exception & e) {
        rejected = strstr(e.what(), "LLAMA_EXT_*") != nullptr && strstr(e.what(), "env.HOME") != nullptr;
        printf("  expected error: %s\n", e.what());
    }
    assert(rejected);

    std::filesystem::remove(path);
    printf("test-ext-preset-env: all tests OK\n");
    return 0;
}

#endif  // LLAMA_EXT_MODEL_TUNE
