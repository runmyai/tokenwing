#include "testing.h"

#include "../tools/server/server-common.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-schema.h"

#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

// The same text cut into tokens differently: the model wrote '"' + 'She', tokenizing the text again gives '"She'.
static void test_server_tokens_common_text_prefix(testing & t) {
    // 1 '"', 2 'She', 3 '"She', 4 ' asked', 5 the special end-of-message token, 6 'hi', 7 ' told', 8 '<|im', 9 '_end|>'
    const std::map<llama_token, std::string> vocab = {
        {1, "\""}, {2, "She"}, {3, "\"She"}, {4, " asked"}, {5, "<|im_end|>"}, {6, "hi"}, {7, " told"}, {8, "<|im"}, {9, "_end|>"},
    };
    const auto piece   = [&](llama_token tok) { return vocab.at(tok); };
    const auto special = [](llama_token tok) { return tok == 5; };
    const auto prefix  = [&](llama_tokens a, llama_tokens b) {
        const server_tokens sa(a, false);
        const server_tokens sb(b, false);
        return sa.get_common_text_prefix(sb, sa.get_common_prefix(sb), piece, special);
    };
    // (as "tokens of the memory, tokens of the request", compared as text for the test's messages)
    const auto P = [](size_t a, size_t b) { return std::to_string(a) + "," + std::to_string(b); };
    const auto str = [](std::pair<size_t, size_t> p) { return std::to_string(p.first) + "," + std::to_string(p.second); };

    // the memory ends after the reply; the request continues with a new message
    t.assert_equal("same text, other cut", P(4, 3), str(prefix({6, 1, 2, 5}, {6, 3, 5, 4})));
    {
        const server_tokens mem(llama_tokens{6, 1, 2, 5}, false);
        const server_tokens req(llama_tokens{6, 3, 5, 4}, false);
        const server_tokens out = mem.spliced(4, req, 3);
        t.assert_true("spliced: the memory's tokens, then the request's rest", out.get_tokens() == llama_tokens{6, 1, 2, 5, 4});
    }
    t.assert_equal("the text really differs after the common part", P(3, 2), str(prefix({6, 1, 2, 4}, {6, 3, 7})));
    t.assert_equal("a special token never matches its spelling as text", P(1, 1), str(prefix({6, 5}, {6, 8, 9})));
    t.assert_equal("the memory's text stops inside a request token", P(1, 1), str(prefix({6, 1}, {6, 3})));
    t.assert_equal("identical lists", P(4, 4), str(prefix({6, 1, 2, 5}, {6, 1, 2, 5})));
}

// White space at the edge of a reply or its thinking, which the chat template trims, is kept as the memory has it.
static void test_server_tokens_common_text_prefix_space(testing & t) {
    // 5 and 6 special (a message's end, the thinking's end)
    const std::map<llama_token, std::string> vocab = {
        {1, "Men"}, {2, " Men"}, {3, " Walk"}, {4, "\n"}, {5, "<|im_end|>"}, {6, "</think>"}, {7, "user"}, {8, "\n\n"}, {9, "Hi"}, {10, " "}, {11, "Walk"},
    };
    const auto piece   = [&](llama_token tok) { return vocab.at(tok); };
    const auto special = [](llama_token tok) { return tok == 5 || tok == 6; };
    const auto run = [&](llama_tokens a, llama_tokens b) {
        const server_tokens sa(a, false);
        const server_tokens sb(b, false);
        const auto p = sa.get_common_text_prefix(sb, sa.get_common_prefix(sb), piece, special);
        return std::to_string(p.first) + "," + std::to_string(p.second);
    };
    t.assert_equal("a space before the reply",       std::string("4,4"), run({6, 2, 3, 5}, {6, 1, 3, 5, 4, 7}));
    t.assert_equal("a space of its own before it",   std::string("5,4"), run({6, 10, 1, 3, 5}, {6, 1, 3, 5, 4, 7}));
    t.assert_equal("line breaks before it",          std::string("6,4"), run({6, 4, 8, 1, 3, 5}, {6, 1, 3, 5, 4, 7}));
    t.assert_equal("a line break after it",          std::string("5,4"), run({6, 1, 3, 4, 5}, {6, 1, 3, 5, 4, 7}));
    t.assert_equal("other line breaks after it",     std::string("4,4"), run({6, 1, 8, 5}, {6, 1, 4, 5, 4, 7}));
    t.assert_equal("the thinking, then the reply",   std::string("7,5"), run({9, 8, 6, 2, 3, 4, 5}, {9, 6, 1, 3, 5, 4, 7}));
    t.assert_equal("an empty reply",                 std::string("3,2"), run({6, 8, 5}, {6, 5, 4, 7}));
    t.assert_equal("the memory ends in a line break", std::string("4,3"), run({6, 1, 3, 4}, {6, 1, 3, 5, 4, 7}));
    t.assert_equal("the memory ends at the message's end: the line break after it stays new", std::string("4,4"), run({6, 2, 3, 5}, {6, 1, 3, 5, 4, 7}));
    t.assert_equal("white space inside the text counts", std::string("2,2"), run({6, 1, 3, 5}, {6, 1, 11, 5, 4}));
    t.assert_equal("another text after the space",   std::string("1,1"), run({6, 2, 3, 5}, {6, 9, 3, 5, 4}));
    t.assert_equal("another special token",          std::string("2,2"), run({6, 1, 4, 5}, {6, 1, 6, 4}));
}

// How much of a request a memory holds: one place cut differently must not make all after it look new.
static void test_server_tokens_match(testing & t) {
    const std::map<llama_token, std::string> vocab = {{1, "\""}, {2, "She"}, {3, "\"She"}, {4, " asked"}, {5, "<|im_end|>"}, {6, "hi"}, {7, " told"}, {8, "</r>"}, {9, "</r>\n"}};
    server_tokens_match match;
    match.piece   = [&](llama_token tok) { return vocab.at(tok); };
    match.special = [](llama_token tok) { return tok == 5; };
    const auto str = [](std::pair<size_t, size_t> p) { return std::to_string(p.first) + "," + std::to_string(p.second); };
    llama_tokens a = {6, 1, 2}, b = {6, 3};
    for (int i = 0; i < 1000; ++i) { a.push_back(4); b.push_back(4); }
    b.push_back(7);
    const server_tokens sa(a, false), sb(b, false);
    t.assert_equal("by text", std::string("1003,1002"), str(match(sa, sb)));
    t.assert_equal("by id only", std::string("1,1"), str(server_tokens_match()(sa, sb)));
    t.assert_equal("the request is shorter", std::string("3,2"), str(match(sa, server_tokens(llama_tokens{6, 3}, false))));

    // a state that can only be continued
    t.assert_equal("goes on",       (size_t) 10, server_state_serves({12, 10}, 12, 40, false, -1));
    t.assert_equal("goes back",     (size_t)  0, server_state_serves({11, 10}, 12, 40, false, -1));
    t.assert_equal("can be cut",    (size_t) 10, server_state_serves({11, 10}, 12, 40, true, -1));
    t.assert_equal("a cut reply",   (size_t) 10, server_state_serves({10, 10}, 12, 10, false, 8));
    t.assert_equal("before it",     (size_t)  0, server_state_serves({7, 7}, 12, 7, false, 8));

    t.assert_equal("up to a text",          (size_t) 3, server_tokens(llama_tokens{6, 4, 8, 7}, false).size_up_to_text("asked</r>", match.piece));
    t.assert_equal("inside a token: before it", (size_t) 2, server_tokens(llama_tokens{6, 4, 9, 7}, false).size_up_to_text("asked</r>", match.piece));
    t.assert_equal("no such text",          (size_t) 0, server_tokens(llama_tokens{6, 4, 7}, false).size_up_to_text("asked</r>", match.piece));
}

// The same with a picture after the difference: the same picture in both is stepped over, another one is not.
static void test_server_tokens_common_text_prefix_media(testing & t) {
    const std::map<llama_token, std::string> vocab = {{1, "\""}, {2, "She"}, {3, "\"She"}, {4, " asked"}, {5, "<|im_end|>"}, {6, "hi"}, {7, " told"}};
    const auto piece   = [&](llama_token tok) { return vocab.at(tok); };
    const auto special = [](llama_token tok) { return tok == 5; };
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    const mtmd_input_chunk * img = chunks[1];
    const size_t n_img = mtmd_input_chunk_get_n_tokens(img);
    const auto list = [&](llama_tokens a, int n_media, llama_tokens b) {
        server_tokens st(a, true);
        for (int i = 0; i < n_media; ++i) { st.push_back(img); }
        for (llama_token x : b) { st.push_back(x); }
        return st;
    };
    const auto str = [](size_t a, size_t b) { return std::to_string(a) + "," + std::to_string(b); };
    const auto run = [&](const server_tokens & a, const server_tokens & b) {
        const auto p = a.get_common_text_prefix(b, a.get_common_prefix(b), piece, special);
        return str(p.first, p.second);
    };
    // the memory: the reply as written, a picture, the next reply; the request: the same text, one new message
    const server_tokens mem = list({6, 1, 2, 5}, 1, {4, 5});
    const server_tokens req = list({6, 3, 5}, 1, {4, 5, 7});
    t.assert_equal("one picture after the difference", str(mem.size(), req.size() - 1), run(mem, req));
    t.assert_equal("no difference, one picture", str(6 + n_img, 6 + n_img), run(list({6, 1, 2, 5}, 1, {4, 5}), list({6, 1, 2, 5}, 1, {4, 5, 7})));
    t.assert_equal("two pictures", str(5 + 2 * n_img, 4 + 2 * n_img), run(list({6, 1, 2, 5}, 2, {5}), list({6, 3, 5}, 2, {5, 7})));
    t.assert_equal("text where the memory has a picture", str(4, 3), run(mem, list({6, 3, 5}, 0, {4, 5, 7})));
    // a read from zero after it: what the memory holds then, and the next request
    const auto p = mem.get_common_text_prefix(req, mem.get_common_prefix(req), piece, special);
    const server_tokens mem2 = mem.spliced(p.first, req, p.second);
    const server_tokens req2 = list({6, 3, 5}, 1, {4, 5, 7, 4});
    t.assert_equal("the next request", str(mem2.size(), req2.size() - 1), run(mem2, req2));
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
    t.test("common_text_prefix", test_server_tokens_common_text_prefix);
    t.test("common_text_prefix_space", test_server_tokens_common_text_prefix_space);
    t.test("match", test_server_tokens_match);
    t.test("common_text_prefix_media", test_server_tokens_common_text_prefix_media);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                p.write(int(i));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

// two cancels noted back to back: neither may be lost when the other arrives, and
// clearing one must not clear the other (the decode loop reads this after its call)
static void test_server_queue_cancel_pending(testing & t) {
    server_queue q;

    q.note_cancel(11);
    q.note_cancel(12);

    t.assert_true("first cancel still pending", q.cancel_pending_for(11));
    t.assert_true("second cancel pending", q.cancel_pending_for(12));

    q.clear_cancel(11);
    t.assert_true("first cancel cleared", !q.cancel_pending_for(11));
    t.assert_true("second cancel survives first clear", q.cancel_pending_for(12));

    q.clear_cancel(12);
    t.assert_true("second cancel cleared", !q.cancel_pending_for(12));

    q.note_cancel(13);
    q.note_cancel(13);
    t.assert_true("duplicate note pending", q.cancel_pending_for(13));
    q.clear_cancel(99);
    t.assert_true("unknown clear keeps pending", q.cancel_pending_for(13));
    q.clear_cancel(13);
    t.assert_true("cleared at the end", !q.cancel_pending_for(13));
}

// a saved state goes on at another context size when it fits, unless the model rotates differently there
static void test_cache_disk_config(testing & t) {
    server_cache_disk::config a;
    a.n_ctx = 65536;
    a.n_seq = 1;
    server_cache_disk::config b = a;
    b.n_ctx = 8192;
    t.assert_true("another context size is no difference", a == b && b == a);
    t.assert_true("fits up to the context", b.fits(8192) && !b.fits(8193) && a.fits(8193));
    b.n_ctx_rope = 32768;   // (only the server knows it, not the file: either side may be the file)
    t.assert_true("other rotation factors are", !(a == b) && !(b == a) && !b.diff(a).empty());
    b.n_ctx = 40000;
    t.assert_true("but not on the same side of them", a == b && b == a);
    a.n_seq = 2;
    t.assert_true("with two sequences each has its share", a.fits(32768) && !a.fits(32769));
    b = a;
    b.type_k = 8;
    t.assert_true("another cache type still is", !(a == b));
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("server_tokens", test_server_tokens);
    t.test("utf8",          test_utf8);
    t.test("sse",           test_sse);
    t.test("json_helpers",  test_json_helpers);
    t.test("lora_helpers",  test_lora_helpers);
    t.test("server_pipe",   test_server_pipe);
    t.test("glob_match",      test_glob_match);
    t.test("dry_sequence_breakers", test_dry_sequence_breakers);
    t.test("cache_disk_config",   test_cache_disk_config);
    t.test("server_queue_cancel", test_server_queue_cancel_pending);

    return t.summary();
}
