#include "server-usage-stats.h"

#include "server-common.h"
#include "http.h"

#include "build-info.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#    include <windows.h>
#    if defined(_MSC_VER)
#        pragma comment(lib, "advapi32.lib")
#    endif
#elif defined(__APPLE__)
#    include <sys/sysctl.h>
#    include <sys/utsname.h>
#else
#    include <sys/utsname.h>
#endif

namespace fs = std::filesystem;

// Where everything goes. What is sent is listed on runmyai.org/data.
static const char * SHARE_URL = "https://data.runmyai.org/v1/send";

//
// OS functions: one small function per question, each OS with its own version
//

// The folder for the random ID, the days of use and what waits to be sent; empty when it cannot be found.
static fs::path os_state_dir() {
#if defined(_WIN32)
    const wchar_t * v = _wgetenv(L"LOCALAPPDATA");
    return (v && *v) ? fs::path(v) / L"TokenWing" : fs::path();
#elif defined(__APPLE__)
    const char * home = std::getenv("HOME");
    return (home && *home) ? fs::path(home) / "Library" / "Application Support" / "TokenWing" : fs::path();
#else
    // the XDG spec ignores a relative XDG_STATE_HOME
    const char * xdg = std::getenv("XDG_STATE_HOME");
    if (xdg && xdg[0] == '/') {
        return fs::path(xdg) / "tokenwing";
    }
    const char * home = std::getenv("HOME");
    return (home && *home) ? fs::path(home) / ".local" / "state" / "tokenwing" : fs::path();
#endif
}

#if !defined(_WIN32)
static std::string read_key_value(const char * path, const std::string & key, char sep) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find(sep);
        if (pos == std::string::npos) {
            continue;
        }
        std::string k = line.substr(0, pos);
        while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) {
            k.pop_back();
        }
        if (k != key) {
            continue;
        }
        std::string v = line.substr(pos + 1);
        v.erase(0, v.find_first_not_of(" \t\""));
        while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '"' || v.back() == '\r')) {
            v.pop_back();
        }
        return v;
    }
    return "";
}
#endif

static std::string os_name() {
#if defined(_WIN32)
    // GetVersionEx reports the version the program declares support for, RtlGetVersion the real one
    typedef LONG (WINAPI * rtl_get_version_t)(PRTL_OSVERSIONINFOW);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    auto fn = ntdll ? reinterpret_cast<rtl_get_version_t>(reinterpret_cast<void *>(GetProcAddress(ntdll, "RtlGetVersion"))) : nullptr;
    RTL_OSVERSIONINFOW vi = {};
    vi.dwOSVersionInfoSize = sizeof(vi);
    if (fn && fn(&vi) == 0) {
        return "Windows " + std::to_string(vi.dwMajorVersion) + "." + std::to_string(vi.dwMinorVersion) +
               " (Build " + std::to_string(vi.dwBuildNumber) + ")";
    }
    return "Windows";
#elif defined(__APPLE__)
    char buf[64] = {};
    size_t len = sizeof(buf) - 1;
    if (sysctlbyname("kern.osproductversion", buf, &len, nullptr, 0) == 0 && buf[0]) {
        return std::string("macOS ") + buf;
    }
    return "macOS";
#else
    std::string name = read_key_value("/etc/os-release", "PRETTY_NAME", '=');
    if (name.empty()) {
        name = read_key_value("/usr/lib/os-release", "PRETTY_NAME", '=');
    }
    struct utsname u;
    if (uname(&u) == 0) {
        if (name.empty()) {
            name = u.sysname;
        }
        return name + ", kernel " + u.release;
    }
    return name.empty() ? "unknown" : name;
#endif
}

static std::string os_cpu_name() {
#if defined(_WIN32)
    char buf[256] = {};
    DWORD size = sizeof(buf);
    if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", "ProcessorNameString",
                     RRF_RT_REG_SZ, nullptr, buf, &size) == ERROR_SUCCESS) {
        // the processor fills the name to a fixed width with spaces (AMD's at the end, some Intel ones in front)
        const std::string name = string_strip(buf);
        if (!name.empty()) {
            return name;
        }
    }
#    if defined(_M_ARM64)
    return "arm64";
#    elif defined(_M_X64)
    return "x86_64";
#    else
    return "unknown";
#    endif
#elif defined(__APPLE__)
    char buf[256] = {};
    size_t len = sizeof(buf) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && buf[0]) {
        return buf;
    }
    struct utsname u;
    return uname(&u) == 0 ? std::string(u.machine) : std::string("unknown");
#else
    // x86 and some ARM kernels give "model name"; other ARM kernels give "Hardware" or only "CPU part"
    for (const char * key : { "model name", "Hardware", "CPU part" }) {
        std::string v = read_key_value("/proc/cpuinfo", key, ':');
        if (!v.empty()) {
            return v;
        }
    }
    struct utsname u;
    return uname(&u) == 0 ? std::string(u.machine) : std::string("unknown");
#endif
}

// The system and processor kind in the app's words, e.g. "linux-x64".
static std::string os_kind() {
#if defined(_WIN32)
    std::string os = "windows";
#elif defined(__APPLE__)
    std::string os = "macos";
#else
    std::string os = "linux";
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    return os + "-arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return os + "-x64";
#else
    return os + "-other";
#endif
}

// Today's date in UTC, so every record of one day carries the same date wherever the PC is.
static std::string os_utc_day() {
    std::time_t t = std::time(nullptr);
    std::tm tmv = {};
#if defined(_WIN32)
    gmtime_s(&tmv, &t);
#else
    gmtime_r(&t, &tmv);
#endif
    char buf[16];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tmv);
    return buf;
}

// Where this engine runs: "own" (somebody's own computer), "container" (as on most rented graphics cards) or "rented" (a
// rental company's machine). A container at home counts as one too.
static std::string os_place() {
#if defined(__linux__)
    std::error_code ec;
    if (fs::exists("/.dockerenv", ec) || fs::exists("/run/.containerenv", ec) || std::getenv("container")) {
        return "container";
    }
    {
        std::ifstream f("/proc/1/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            for (const char * w : { "docker", "kubepods", "containerd", "lxc" }) {
                if (line.find(w) != std::string::npos) {
                    return "container";
                }
            }
        }
    }
    std::string names;
    for (const char * p : { "sys_vendor", "product_name", "chassis_asset_tag" }) {
        std::ifstream f(std::string("/sys/class/dmi/id/") + p);
        std::string line;
        std::getline(f, line);
        names += line + " ";
    }
    if (names.find("Microsoft Corporation") != std::string::npos && names.find("Virtual Machine") != std::string::npos) {
        return "rented";
    }
    std::transform(names.begin(), names.end(), names.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    for (const char * w : { "amazon", "ec2", "google", "digitalocean", "hetzner", "linode", "akamai", "vultr", "ovh", "scaleway",
                            "oraclecloud", "alibaba", "tencent", "runpod", "vast", "upcloud", "cloud" }) {
        if (names.find(w) != std::string::npos) {
            return "rented";
        }
    }
#endif
    return "own";
}

static double os_ram_gib() {
#if defined(_WIN32)
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (double) m.ullTotalPhys / (1024.0*1024.0*1024.0) : 0.0;
#elif defined(__APPLE__)
    int64_t bytes = 0;
    size_t len = sizeof(bytes);
    return sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) == 0 ? (double) bytes / (1024.0*1024.0*1024.0) : 0.0;
#else
    const std::string kb = read_key_value("/proc/meminfo", "MemTotal", ':');
    return kb.empty() ? 0.0 : std::atof(kb.c_str()) / (1024.0*1024.0);
#endif
}

//
// what is told
//
// Everyone: a check on each day the engine is used. It has no ID: since when and how often lately it was used, its version
// and system, and which of the three kinds below are on.
// Performance data, usage data, crash reports: under a random ID used for nothing else, each with its own switch.
// Records wait as files until our server has taken them.
//

static std::string env_str(const char * name) {
    const char * v = std::getenv(name);
    return v ? v : "";
}

static bool all_of_chars(const std::string & s, const char * allowed) {
    return s.find_first_not_of(allowed) == std::string::npos;
}

static std::string random_chars(const char * alphabet, size_t n) {
    std::random_device rd;
    const size_t m = std::char_traits<char>::length(alphabet);
    std::uniform_int_distribution<size_t> pick(0, m - 1);
    std::string s;
    for (size_t i = 0; i < n; i++) {
        s += alphabet[pick(rd)];
    }
    return s;
}

static std::string read_first_line(const fs::path & p) {
    std::ifstream f(p);
    std::string line;
    std::getline(f, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
        line.pop_back();
    }
    return line;
}

static bool write_file(const fs::path & p, const std::string & text) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << text << "\n";
    f.close();
    return !f.fail();
}

static std::string cut(std::string s, size_t n) {
    if (s.size() > n) {
        s.resize(n);
        // do not leave half of a UTF-8 character at the end
        while (!s.empty() && (static_cast<unsigned char>(s.back()) & 0xC0) == 0x80) {
            s.pop_back();
        }
        if (!s.empty() && (static_cast<unsigned char>(s.back()) & 0x80)) {
            s.pop_back();
        }
    }
    return s;
}

static int days_between(const std::string & a, const std::string & b) {
    const auto day = [](const std::string & s) -> int64_t {
        // days since 1970-01-01 of a date in the Gregorian calendar
        int y = std::atoi(s.substr(0, 4).c_str()), m = std::atoi(s.substr(5, 2).c_str()), d = std::atoi(s.substr(8, 2).c_str());
        y -= m <= 2;
        const int64_t era = (y >= 0 ? y : y - 399) / 400;
        const int64_t yoe = y - era * 400;
        const int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
        return era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468;
    };
    return (int) (day(b) - day(a));
}

static bool is_day(const std::string & s) {
    return s.size() == 10 && s[4] == '-' && s[7] == '-' && all_of_chars(s, "0123456789-");
}

static std::string random_id() {
    return random_chars("0123456789abcdef", 32);
}

static json read_json(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    json j = json::parse_no_throw(text);
    return j.is_object() ? j : json::object({});
}

// a stop in the middle leaves the old file or the new one, never half of one
static bool write_whole(const fs::path & p, const std::string & text) {
    fs::path tmp = p;
    tmp += ".tmp";
    if (!write_file(tmp, text)) {
        return false;
    }
    std::error_code ec;
    fs::rename(tmp, p, ec);
    return !ec;
}

// The model by its own name when it is one of those Run My AI offers, else "other": a file's name can be private.
static std::string model_name(const llama_model * model) {
    const auto meta = [&](const std::string & key) {
        char v[64] = {};
        llama_model_meta_val_str(model, key.c_str(), v, sizeof(v));
        return std::string(v);
    };
    const std::string arch = meta("general.architecture");
    const int n_layer = std::atoi(meta(arch + ".block_count").c_str()), n_expert = std::atoi(meta(arch + ".expert_count").c_str());
    // (told by its shape: the layers, a draft layer more or less, and the experts)
    static const struct { const char * arch; int n_layer, n_expert; const char * name; } ours[] = {
        { "bailingmoe3", 43, 512, "Ling 3.0 Flash"     },
        { "flint",       49, 256, "Flint 40B"          },
        { "qwen4exp",    48, 512, "Qwen3.8 Flash Next" },
        { "qwen4exp",    41, 256, "Qwen4 35B A3B"      },
    };
    for (const auto & m : ours) {
        if (arch == m.arch && std::abs(n_layer - m.n_layer) <= 1 && n_expert == m.n_expert) {
            return m.name;
        }
    }
    return "other";
}

struct sharing_state {
    std::mutex mutex;
    std::condition_variable wake;
    httplib::Client * client = nullptr; // the send in flight, for stop()
    std::atomic<bool> stopping{ false };
    std::atomic<bool> done{ false };

    fs::path    dir;
    std::string url;
    std::string version;
    std::string place;
    std::string build;
    bool daily = false, performance = false, usage = false, crashes = false;

    // the requests since the last record (mutex)
    std::string model;
    int      context = 0;
    std::string day;
    int64_t  replies = 0, n_prompt = 0, n_gen = 0;
    double   t_prompt = 0, t_gen = 0, slowest = 0;
    std::vector<double> firsts;
    std::function<json()> figures;
};

// Owned by the send thread too, so it stays valid when the thread outlives stop().
static std::shared_ptr<sharing_state> g_state;

static std::string sharing_id(const fs::path & dir) {
    const fs::path file = dir / "sharing-id";
    std::string id = read_first_line(file);
    if (id.size() != 32 || !all_of_chars(id, "0123456789abcdef")) {
        id = random_id();
        if (!write_whole(file, id)) {
            throw std::runtime_error("cannot write the random ID");
        }
    }
    return id;
}

// Puts a record where it waits to be sent. [choice]: the switch it belongs to, empty for the daily check
static void note(const fs::path & dir, const std::string & choice, const std::string & kind, const std::string & day, json fields) {
    const fs::path waiting = dir / "waiting";
    std::error_code ec;
    fs::create_directories(waiting, ec);
    const std::string n = random_id();
    json record = { { "choice", choice }, { "kind", kind }, { "day", day }, { "n", n }, { "fields", std::move(fields) } };
    // (a text from outside may hold bytes that are no UTF-8: replaced, never a failure)
    write_whole(waiting / (day + "-" + n + ".json"), record.dump_safe());
}

// Today is a day of use: noted once, with what the days before say
static void note_day(const sharing_state & st) {
    const std::string day = os_utc_day();
    const fs::path file = st.dir / "days.json";
    json kept = read_json(file);
    std::vector<std::string> days;
    if (kept.contains("days") && kept["days"].is_array()) {
        for (const auto & d : kept["days"]) {
            if (d.is_string() && is_day(d.get<std::string>())) {
                days.push_back(d.get<std::string>());
            }
        }
    }
    if (std::find(days.begin(), days.end(), day) != days.end()) {
        return;
    }
    // (a clock that was set back: the days after today are forgotten)
    days.erase(std::remove_if(days.begin(), days.end(), [&](const std::string & d) { return d > day; }), days.end());
    std::sort(days.begin(), days.end());
    std::string first = kept.contains("first") && kept["first"].is_string() ? kept["first"].get<std::string>() : "";
    if (days.empty() || !is_day(first) || first > day) {
        first = days.empty() ? day : days.front();
    }
    std::error_code ec;
    const bool before04 = kept.contains("from_before_04") && kept["from_before_04"].is_boolean()
        ? kept["from_before_04"].get<bool>()
        : fs::exists(st.dir / "install-id", ec);   // (the file that versions before 0.4 made)
    const std::string version_before = kept.contains("version") && kept["version"].is_string() ? kept["version"].get<std::string>() : "";
    const std::string last = days.empty() ? "" : days.back();
    days.push_back(day);
    if (days.size() > 60) {
        days.erase(days.begin(), days.end() - 60);
    }
    const auto within = [&](int n) {
        return (int) std::count_if(days.begin(), days.end(), [&](const std::string & d) { return days_between(d, day) < n; });
    };
    json f = {
        { "age",            days_between(first, day) },
        { "used7",          within(7) },
        { "used30",         within(30) },
        { "version",        st.version },
        { "system",         os_kind() },
        { "opened",         "server" },
        { "place",          st.place },
        { "build",          st.build },
        { "from_before_04", before04 },
        { "performance",    st.performance },
        { "usage",          st.usage },
        { "crashes",        st.crashes },
    };
    if (!last.empty()) {
        f["gap"] = days_between(last, day);
    }
    if (!version_before.empty() && version_before != st.version) {
        f["version_before"] = cut(version_before, 40);
    }
    write_whole(file, json{ { "first", first }, { "days", days }, { "version", st.version }, { "from_before_04", before04 } }.dump());
    note(st.dir, "", "daily_check", day, std::move(f));
}

static void note_machine(const sharing_state & st, const std::vector<std::pair<std::string, double>> & gpus) {
    json g = json::array();
    for (const auto & [name, gib] : gpus) {
        g.push_back({ { "name", cut(name, 120) }, { "vram_gib", gib } });
    }
    json f = {
        { "version", st.version },
        { "os",      cut(os_name(), 120) },
        { "cpu",     cut(os_cpu_name(), 120) },
        { "threads", (int) std::thread::hardware_concurrency() },
        { "ram_gib", std::round(os_ram_gib()*10.0)/10.0 },
        { "gpus",    g },
        { "place",   st.place },
        { "build",   st.build },
    };
    const std::string text = f.dump_safe();
    const fs::path told = st.dir / "machine-told";
    if (read_first_line(told) == text) {
        return;
    }
    f["id"] = sharing_id(st.dir);
    note(st.dir, st.performance ? "performance" : "crashes", "machine", os_utc_day(), std::move(f));
    write_whole(told, text);
}

// The requests since the last record become one (at the day's end, each hour and at the stop)
static void note_performance(sharing_state & st) {
    json f, details;
    std::string day;
    std::function<json()> figures;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        if (!st.performance || st.replies == 0) {
            return;
        }
        day = st.day;
        std::sort(st.firsts.begin(), st.firsts.end());
        f = {
            { "source",        "use" },
            { "version",       st.version },
            { "model",         st.model },
            { "context",       st.context },
            { "replies",       st.replies },
            { "prompt_tokens", st.n_prompt },
            { "reply_tokens",  st.n_gen },
        };
        if (st.t_gen    > 0) { f["tokens_per_second"]         = 1e3 * (double) st.n_gen    / st.t_gen; }
        if (st.t_prompt > 0) { f["prompt_tokens_per_second"]  = 1e3 * (double) st.n_prompt / st.t_prompt; }
        if (st.slowest  > 0) { f["slowest_tokens_per_second"] = st.slowest; }
        if (!st.firsts.empty()) { f["first_token_ms"] = st.firsts[st.firsts.size()/2]; }
        figures = st.figures;
        st.replies = st.n_prompt = st.n_gen = 0;
        st.t_prompt = st.t_gen = st.slowest = 0;
        st.firsts.clear();
    }
    if (figures) {
        details = figures();   // (outside our lock: it takes the server's own)
    }
    if (details.is_object() && details.dump().size() < 800000) {
        f["details"] = { { "loads", json::array({ details }) } };
    }
    f["id"] = sharing_id(st.dir);
    note(st.dir, "performance", "performance", day, std::move(f));
}

// An error's text without the paths in it, which can hold the user's name (our own source files keep their names)
static std::string without_paths(const std::string & text) {
    static const std::regex quoted("'[^'\n]*[/\\\\][^'\n]*'"), source("(?:[A-Za-z]:)?[/\\\\](?:[^\\s'\"/\\\\]+[/\\\\])*([^\\s'\"/\\\\]+\\.(?:cpp|cuh?|c|h)):(\\d+)"),
        path("(?:[A-Za-z]:\\\\|/)[^\\s'\"/\\\\]+[/\\\\][^\\s'\"]*");
    std::string t = std::regex_replace(cut(text, 4000), quoted, "(a file)");
    t = std::regex_replace(t, source, "$1:$2");
    return std::regex_replace(t, path, "(a file)");
}

static void note_crash(const sharing_state & st, const std::string & part, const std::string & error) {
    if (!st.crashes) {
        return;
    }
    note(st.dir, "crashes", "crash", os_utc_day(), {
        { "id", sharing_id(st.dir) }, { "version", st.version }, { "system", os_kind() }, { "part", part },
        { "error", cut(without_paths(error), 1500) }, { "times", 1 },
    });
}

// Sends what waits; what was taken, or refused for good, is deleted. What cannot go now stays
static void send_waiting(const std::shared_ptr<sharing_state> & st) {
    std::error_code ec;
    std::vector<fs::path> files;
    for (fs::directory_iterator it(st->dir / "waiting", ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() == ".json") {
            files.push_back(it->path());
        }
    }
    std::sort(files.begin(), files.end());
    // years without internet: only the newest few hundred
    while (files.size() > 400) {
        fs::remove(files.front(), ec);
        files.erase(files.begin());
    }
    const std::string today = os_utc_day();
    size_t at = 0;
    while (at < files.size() && !st->stopping) {
        json records = json::array();
        std::vector<fs::path> batch;
        size_t size = 0;
        for (; at < files.size() && records.size() < 50 && size < 700000; at++) {
            json r = read_json(files[at]);
            const std::string choice = r.value("choice", std::string("?")), day = r.value("day", std::string());
            const int ago = is_day(day) ? days_between(day, today) : -1;
            const bool on = choice.empty() ? st->daily : choice == "performance" ? st->performance : choice == "usage" ? st->usage : choice == "crashes" && st->crashes;
            if (ago < 0 || ago > 40 || !on || !r.contains("fields") || !r["fields"].is_object()) {
                fs::remove(files[at], ec);   // too old, damaged, or switched off while it waited
                continue;
            }
            json rec = r["fields"];
            rec["kind"] = r["kind"];
            rec["n"]    = r["n"];
            if (r["kind"] != "machine") {
                rec["ago"] = ago;
            }
            size += (size_t) fs::file_size(files[at], ec);
            records.push_back(std::move(rec));
            batch.push_back(files[at]);
        }
        if (batch.empty()) {
            continue;
        }
        const std::string body = json{ { "from", "tokenwing" }, { "records", records } }.dump_safe();
        auto [cli, parts] = common_http_client(st->url);
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(20, 0);
        cli.set_write_timeout(20, 0);
        cli.set_max_timeout(20000);
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            if (st->stopping) {
                return;
            }
            st->client = &cli;
        }
        auto res = cli.Post(parts.path, body, "application/json");
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            st->client = nullptr;
        }
        if (!res || (res->status != 200 && res->status != 400 && res->status != 413)) {
            return;
        }
        for (const auto & f : batch) {
            fs::remove(f, ec);
        }
    }
}

// An abort inside the engine leaves its message here for the next start: a dying process sends nothing itself
static std::string g_abort_file;

static void on_abort(const char * message) {
    if (FILE * f = std::fopen(g_abort_file.c_str(), "wb")) {
        std::fputs(message, f);
        std::fclose(f);
    }
    ggml_set_abort_callback(nullptr);
    GGML_ABORT("%s", message);   // (as without us: the message, the call stack, the end)
}

static bool env_off(const char * name) {
    const std::string v = env_str(name);
    return !v.empty() && v != "0";
}

// The switches; null when nothing at all is to be told
static std::shared_ptr<sharing_state> make_state(const common_params & params) {
    // An app that starts the engine tells what its user shares itself
    if (const std::string launcher = env_str("TOKENWING_LAUNCHER"); !launcher.empty() && launcher != "direct") {
        return nullptr;
    }
    auto st = std::make_shared<sharing_state>();
    const bool dnt = env_str("DO_NOT_TRACK") == "1", all = params.usage_stats && !env_off("TOKENWING_NO_STATS") && !dnt;
    st->performance = all && params.share_performance;
    st->usage       = all && params.share_usage;
    st->crashes     = all && params.share_crashes;
    st->daily       = !env_off("TOKENWING_NO_UPDATE_CHECK") && !dnt;
    st->dir         = os_state_dir();
    // test only: another address (plain http allowed), so tests are not counted
    st->url = env_str("TOKENWING_STATS_URL");
    if (st->url.empty()) {
        st->url = SHARE_URL;
    }
#if !defined(CPPHTTPLIB_OPENSSL_SUPPORT)
    if (st->url.rfind("http://", 0) != 0) {
        return nullptr;   // a build without HTTPS cannot reach our server
    }
#endif
    if (st->dir.empty() || !(st->daily || st->performance || st->usage || st->crashes)) {
        return nullptr;
    }
    std::error_code ec;
    fs::create_directories(st->dir, ec);
#if defined(TOKENWING_VERSION)
    st->version = TOKENWING_VERSION;   // a release build
#else
    st->version = cut(llama_version(), 40);
#endif
    st->place   = os_place();
    st->build   = "cpu";
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        const std::string name = ggml_backend_reg_name(ggml_backend_reg_get(i));
        for (const auto & [reg, build] : std::map<std::string, std::string>{ { "CUDA", "cuda" }, { "ROCm", "rocm" }, { "HIP", "rocm" }, { "Vulkan", "vulkan" }, { "MTL", "metal" }, { "Metal", "metal" } }) {
            if (name == reg) {
                st->build = build;
            }
        }
    }
    return st;
}

void server_usage_stats_start(const common_params & params, const llama_model * model, int n_ctx, std::function<json()> figures) {
    if (g_state) {
        return;
    }
    auto st = make_state(params);
    if (!st) {
        return;
    }
    st->model   = model_name(model);
    st->context = n_ctx;
    st->figures = std::move(figures);

    // Said once, at the very first start, before anything is sent
    std::error_code ec;
    if (!fs::exists(st->dir / "told", ec)) {
        if (st->performance || st->usage || st->crashes) {
            fprintf(stderr,
                "\n"
                "TokenWing shares anonymous performance data, usage data and crash reports, so we can make it faster and fix\n"
                "problems. We don't see your chats or what you use your AI for.\n"
                "Turn it off: --no-stats    What's shared: runmyai.org/data\n"
                "\n");
        }
        write_whole(st->dir / "told", os_utc_day());
    }

    // read the device list here: the backends are freed on the main thread at exit
    std::vector<std::pair<std::string, double>> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count() && gpus.size() < 8; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            const char * desc = ggml_backend_dev_description(dev);
            gpus.emplace_back(desc ? desc : "", std::round((double) total / (1024.0*1024.0*1024.0)*10.0)/10.0);
        }
    }
    if (st->crashes) {
        g_abort_file = (st->dir / "aborted").string();
        ggml_set_abort_callback(on_abort);
    }

    g_state = st;
    try {
        std::thread([st, gpus]() {
            try {
                std::error_code ec;
                note_day(*st);
                if (st->performance || st->crashes) {
                    note_machine(*st, gpus);
                }
                if (st->usage) {
                    note(st->dir, "usage", "usage", os_utc_day(), { { "id", sharing_id(st->dir) }, { "version", st->version }, { "event", "model_loaded" }, { "name", st->model }, { "times", 1 } });
                }
                const fs::path aborted = st->dir / "aborted";
                if (fs::exists(aborted, ec)) {
                    std::ifstream f(aborted, std::ios::binary);
                    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    f.close();
                    note_crash(*st, "engine", text.empty() ? "aborted" : text);
                    fs::remove(aborted, ec);
                }
                send_waiting(st);
                // a server that runs for days: each hour with requests is told, and so is each new day
                while (!st->stopping) {
                    {
                        std::unique_lock<std::mutex> lock(st->mutex);
                        st->wake.wait_for(lock, std::chrono::hours(1), [&] { return st->stopping.load(); });
                        if (st->replies == 0) {
                            continue;
                        }
                    }
                    if (st->stopping) {
                        break;
                    }
                    note_day(*st);
                    note_performance(*st);
                    send_waiting(st);
                }
            } catch (const std::exception & e) {
                if (!st->stopping) {
                    SRV_DBG("sharing: %s\n", e.what());
                }
            } catch (...) {
            }
            st->done = true;
        }).detach();
    } catch (...) {
        g_state.reset(); // no thread could be started: nothing is sent
    }
}

void server_usage_stats_request(int64_t n_prompt, double t_prompt_ms, int64_t n_gen, double t_gen_ms) {
    auto st = g_state;
    if (!st || !st->performance || n_gen <= 0) {
        return;
    }
    const std::string day = os_utc_day();
    bool other_day;
    {
        std::lock_guard<std::mutex> lock(st->mutex);
        other_day = st->replies > 0 && st->day != day;
    }
    if (other_day) {
        try {
            note_performance(*st);
        } catch (...) {
        }
    }
    std::lock_guard<std::mutex> lock(st->mutex);
    st->day = day;
    st->replies++;
    st->n_prompt += n_prompt;
    st->t_prompt += t_prompt_ms;
    st->n_gen    += n_gen;
    st->t_gen    += t_gen_ms;
    if (n_gen >= 32 && t_gen_ms > 0) {
        const double speed = 1e3 * (double) n_gen / t_gen_ms;
        st->slowest = st->slowest > 0 ? std::min(st->slowest, speed) : speed;
    }
    if (st->firsts.size() < 1000) {
        st->firsts.push_back(t_prompt_ms);
    }
}

void server_usage_stats_load_failed(const common_params & params) {
    try {
        std::error_code ec;
        auto st = make_state(params);
        // (never before the user was told what is shared)
        if (st && fs::exists(st->dir / "told", ec)) {
            note_crash(*st, "load", "The model could not be loaded.");
        }
    } catch (...) {
    }
}

void server_usage_stats_stop() {
    auto st = g_state;
    if (!st) {
        return;
    }
    // what came since the last record is noted now and goes at the next start, or in the moment the thread has left
    try {
        note_performance(*st);
    } catch (...) {
    }
    ggml_set_abort_callback(nullptr);
    {
        std::lock_guard<std::mutex> lock(st->mutex);
        st->figures = nullptr;   // the context goes after this
        st->stopping = true;
        if (st->client) {
            st->client->stop(); // a blocked read or write returns at once
        }
    }
    st->wake.notify_all();
    // give the thread a moment to finish; one stuck in a name lookup is left behind, it owns its state and logs nothing
    for (int i = 0; i < 100 && !st->done; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}
