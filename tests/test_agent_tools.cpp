// tests/test_agent_tools.cpp — [v2.2-agent-tools] Deterministic ASan+UBSan unit tests for:
//   1. Muse-Glimmer / GPT-4o BPE multi-digit pre-tokenizer fix + 0 regression on qwen4/qwen2/llama3/gemma4/tekken
//   2. OpenAI tools / tool_choice / structured messages (content:null, tool_calls, role:"tool", image_url)
//   3. Muse Harmony/Atem formatting & parsing (single, parallel, nested JSON, restraint, malformed, channel separation)
//   4. Qwen3 Hermes JSON & Qwen4 XML <tool_call> / <tool_response> formatting & parsing (+ <think> separation & malformed)
//   5. Streaming ChatStreamParser (1-byte & multi-byte chunking) + SSE delta.tool_calls JSON/UTF-8 emission
#include "bpe_tokenizer.hpp"
#include "server/chat_format.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace orochi;

// Helper: populate a synthetic BpeTokenizer with explicit tokens and BPE merges
static void add_tok(BpeTokenizer& tok, const std::string& raw_bytes, int id, bool is_special = false) {
    std::string bpe_sym;
    if (is_special || tok.use_metaspace) {
        bpe_sym = raw_bytes;
    } else {
        for (unsigned char b : raw_bytes) bpe_sym += tok.byte_to_u8[b];
    }
    tok.vocab[bpe_sym] = id;
    if ((size_t)id >= tok.id_to_tok.size()) tok.id_to_tok.resize((size_t)id + 1);
    tok.id_to_tok[id] = bpe_sym;
    if (is_special) tok.added_tokens.push_back({bpe_sym, id});
}

static void add_merge(BpeTokenizer& tok, const std::string& a_raw, const std::string& b_raw, int rank) {
    std::string a, b;
    for (unsigned char c : a_raw) a += tok.byte_to_u8[c];
    for (unsigned char c : b_raw) b += tok.byte_to_u8[c];
    tok.merges[a + '\x01' + b] = rank;
}

static BpeTokenizer make_synth_muse_tok() {
    BpeTokenizer tok;
    int next_id = 0;
    // Register all single ASCII bytes
    for (int b = 0; b < 128; ++b) {
        add_tok(tok, std::string(1, (char)b), next_id++);
    }
    // Multi-char tokens present in Muse / o200k vocab
    const char* words[] = {
        "sha", "25", "256", "_f", "_fi", "_fil", "_file",
        "dr", "dro", "drop", "04", "CV", "CVE", "20", "202", "55", "551", "82",
        "de", "dea", "dead", "be", "ef", "12", "123", "45", "456",
        "80", "808", "84", "844", " /", "/v", "/va", "/var",
        "/q", "/qu", "/qua", "/quar", "/quara", "/quaran", "/quarant", "/quaranti", "/quarantin", "/quarantine",
        "/d", "/dr", "/dro", "/drop",
        "Ca", "Cam", "Came", "Camel", "Cas", "Case", "Wo", "Wor", "Word",
        "HT", "HTT", "HTTP", "HTTPS", "HTTPSe", "HTTPSer", "HTTPServ", "HTTPServe", "HTTPServer",
        "do", "don", "don'", "don't", " {\"a\":", " {\"" , "\":", " [", "va", "var",
        "00", "000", "01", "02", "WE", "WE'", "WE'L", "WE'LL",
    };
    for (const char* w : words) add_tok(tok, w, next_id++);

    // Build sequential merges for every multi-char word above
    int rank = 0;
    auto add_chain = [&](const std::string& s) {
        for (size_t k = 1; k < s.size(); ++k) {
            std::string left = s.substr(0, k);
            std::string right = s.substr(k, 1);
            std::string joined = left + right;
            if (tok.vocab.find(tok.byte_to_u8[(unsigned char)joined[0]]) != tok.vocab.end() || true) {
                std::string sym_j;
                for (unsigned char b : joined) sym_j += tok.byte_to_u8[b];
                if (tok.vocab.find(sym_j) == tok.vocab.end()) add_tok(tok, joined, next_id++);
            }
            add_merge(tok, left, right, rank++);
        }
    };
    add_chain("sha");
    add_chain("256");
    add_chain("_file");
    add_chain("/var");
    add_chain("var");
    add_chain("/quarantine");
    add_chain("/drop");
    add_chain("drop");
    add_merge(tok, "/", "drop", rank++);
    add_merge(tok, "/", "var", rank++);
    add_chain("04");
    add_chain("CVE");
    add_chain("202");
    add_chain("551");
    add_chain("82");
    add_chain("dead");
    add_chain("be");
    add_chain("ef");
    add_chain("123");
    add_chain("456");
    add_chain("808");
    add_chain("844");
    add_chain(" /");
    add_chain("Camel");
    add_chain("Case");
    add_chain("Word");
    add_chain("HTTPServer");
    add_chain("don't");
    add_chain("WE'LL");
    add_chain(" {\"");
    add_chain("\":");
    add_chain(" [");
    add_chain("000");
    add_chain("01");
    add_chain("02");

    // Muse Harmony special tokens (triggers automatic GPT-4o / Muse pre-tokenizer!)
    add_tok(tok, "<|begin_of_text|>", 200000, true);
    add_tok(tok, "<|end_of_text|>", 200001, true);
    add_tok(tok, "<|eom|>", 200007, true);
    add_tok(tok, "<|eot|>", 200008, true);
    add_tok(tok, "<|start|>", 200022, true);
    add_tok(tok, "<|message|>", 200023, true);
    std::sort(tok.added_tokens.begin(), tok.added_tokens.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return tok;
}

static BpeTokenizer make_synth_qwen_tok(bool qwen4) {
    BpeTokenizer tok;
    tok.use_qwen4_pretok = qwen4;
    int next_id = 0;
    for (int b = 0; b < 128; ++b) add_tok(tok, std::string(1, (char)b), next_id++);
    // Even if multi-digit merges hypothetically existed, qwen2 & qwen4 MUST split digits individually
    add_tok(tok, "25", next_id++);
    add_tok(tok, "256", next_id++);
    add_merge(tok, "2", "5", 0);
    add_merge(tok, "25", "6", 1);
    add_tok(tok, "<|im_start|>", 151644, true);
    add_tok(tok, "<|im_end|>", 151645, true);
    add_tok(tok, "<tool_call>", 151657, true);
    add_tok(tok, "</tool_call>", 151658, true);
    add_tok(tok, "<tool_response>", 151665, true);
    add_tok(tok, "</tool_response>", 151666, true);
    add_tok(tok, "<think>", 151667, true);
    add_tok(tok, "</think>", 151668, true);
    std::sort(tok.added_tokens.begin(), tok.added_tokens.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return tok;
}

static std::vector<std::string> decode_pieces(const BpeTokenizer& tok, const std::vector<int>& ids) {
    std::vector<std::string> out;
    out.reserve(ids.size());
    for (int id : ids) out.push_back(tok.decode_token(id));
    return out;
}

static void assert_pieces(const BpeTokenizer& tok, const std::string& input,
                          const std::vector<std::string>& expected) {
    auto ids = tok.encode(input);
    auto got = decode_pieces(tok, ids);
    if (got != expected) {
        fprintf(stderr, "[FAIL] BPE mismatch on %s\n  got     :", input.c_str());
        for (const auto& s : got) fprintf(stderr, " '%s'", s.c_str());
        fprintf(stderr, "\n  expected:");
        for (const auto& s : expected) fprintf(stderr, " '%s'", s.c_str());
        fprintf(stderr, "\n");
        std::abort();
    }
    assert(tok.decode(ids) == input);
}

static void test_muse_bpe_multidigit_and_regressions() {
    // 1. Muse auto-detected GPT-4o pre-tokenizer
    BpeTokenizer muse = make_synth_muse_tok();
    assert(muse.is_gpt4o_family());

    // Exact multi-digit identifiers & strings from 2026-12-20 Muse tool-calling bakeoff
    assert_pieces(muse, "sha256_file", {"sha", "256", "_file"});
    assert_pieces(muse, "drop_04", {"drop", "_", "04"});
    assert_pieces(muse, "/var/quarantine/drop_04", {"/var", "/quarantine", "/drop", "_", "04"});
    assert_pieces(muse, "CVE-2025-55182", {"CVE", "-", "202", "5", "-", "551", "82"});
    assert_pieces(muse, "0xdeadbeef1234", {"0", "x", "dead", "be", "ef", "123", "4"});
    assert_pieces(muse, "[8080, 8443]", {"[", "808", "0", ",", " ", "844", "3", "]"});
    assert_pieces(muse, " {\"a\":123456}", {" {\"", "a", "\":", "123", "456", "}"});
    assert_pieces(muse, "CamelCaseWord", {"Camel", "Case", "Word"});
    assert_pieces(muse, "HTTPServer", {"HTTPServer"});
    assert_pieces(muse, "don't WE'LL", {"don't", " ", "WE'LL"});
    assert_pieces(muse, "00001-of-00002", {"000", "01", "-", "o", "f", "-", "000", "02"});
    // Critical GPT-4o branch 4 slash rule: ">/var" splits ">" + "/" + "var", whereas "/var" stays "/var"!
    assert_pieces(muse, ">/var", {">", "/", "var"});
    assert_pieces(muse, " /var", {" /", "var"});

    // 2. Zero regression on Qwen4 (single-digit \p{N})
    BpeTokenizer q4 = make_synth_qwen_tok(true);
    assert(!q4.is_gpt4o_family());
    assert_pieces(q4, "256", {"2", "5", "6"});

    // 3. Zero regression on Qwen2/Qwen3 (single-digit \p{N})
    BpeTokenizer q2 = make_synth_qwen_tok(false);
    assert(!q2.is_gpt4o_family());
    assert_pieces(q2, "256", {"2", "5", "6"});

    // 4. Zero regression on Llama-3 (does not trigger is_gpt4o_family)
    BpeTokenizer l3;
    for (int b = 0; b < 128; ++b) add_tok(l3, std::string(1, (char)b), b);
    add_tok(l3, "<|start_header_id|>", 128006, true);
    add_tok(l3, "<|end_header_id|>", 128007, true);
    assert(!l3.is_gpt4o_family());
    assert(l3.decode(l3.encode("Hello 256")) == "Hello 256");

    // 5. Zero regression on Gemma-4 metaspace
    BpeTokenizer g4;
    g4.use_metaspace = true;
    add_tok(g4, "\xE2\x96\x81", 1);
    add_tok(g4, "a", 2);
    add_tok(g4, "b", 3);
    add_tok(g4, "\xE2\x96\x81" "b", 4);
    g4.merges[std::string("\xE2\x96\x81") + '\x01' + "b"] = 0;
    assert(!g4.is_gpt4o_family());
    auto g4_ids = g4.encode("a b");
    assert(g4_ids.size() == 2 && g4_ids[0] == 2 && g4_ids[1] == 4);
    assert(g4.decode(g4_ids) == "a b");

    // 6. HF tokenizer.json loader distinguishes GPT-4o (p{Lu} + p{N}{1,3}) vs Tekken (p{Lu} only)
    fs::path tmp = fs::temp_directory_path() / "orochi_test_bpe_v22";
    fs::create_directories(tmp);
    {
        std::ofstream f(tmp / "tokenizer.json");
        f << "{\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}]*[\\\\p{Ll}]+|\\\\p{N}{1,3}\"}},"
          << "\"model\":{\"vocab\":{\"2\":0,\"5\":1,\"6\":2,\"25\":3,\"256\":4},\"merges\":[\"2 5\",\"25 6\"]}}";
    }
    BpeTokenizer hf_gpt4o;
    assert(hf_gpt4o.load(tmp.string()));
    assert(hf_gpt4o.use_gpt4o_pretok && !hf_gpt4o.use_tekken_pretok);
    assert(hf_gpt4o.encode("256") == std::vector<int>({4}));

    {
        std::ofstream f(tmp / "tokenizer.json");
        f << "{\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}]*[\\\\p{Ll}]+|\\\\p{N}\"}},"
          << "\"model\":{\"vocab\":{\"2\":0,\"5\":1,\"6\":2,\"25\":3,\"256\":4},\"merges\":[\"2 5\",\"25 6\"]}}";
    }
    BpeTokenizer hf_tekken;
    assert(hf_tekken.load(tmp.string()));
    assert(hf_tekken.use_tekken_pretok && !hf_tekken.use_gpt4o_pretok);
    assert(hf_tekken.encode("256") == std::vector<int>({0, 1, 2}));
    fs::remove_all(tmp);

    printf("[PASS] Suite 1: Muse BPE multi-digit pre-tokenizer + 0 regressions (qwen4/qwen2/llama3/gemma4/tekken)\n");
}

static std::string sample_tools_json() {
    return R"([
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get the current weather for a city.",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {"type": "string"},
              "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            "required": ["location", "unit"]
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "deploy_service",
          "description": "Deploy a service with replicas, ports array, and env map.",
          "parameters": {
            "type": "object",
            "properties": {
              "service": {"type": "string"},
              "replicas": {"type": "integer"},
              "threshold": {"type": "number"},
              "enabled": {"type": "boolean"},
              "version_code": {"type": "string"},
              "ports": {"type": "array", "items": {"type": "integer"}},
              "env": {"type": "object"}
            },
            "required": ["service", "replicas", "ports", "env"]
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "sha256_file",
          "description": "Compute SHA-256 hex digest of a file.",
          "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
          }
        }
      }
    ])";
}

static void test_request_parsing_and_tool_choice() {
    auto tools = parse_tools_array(sample_tools_json());
    assert(tools.size() == 3);
    assert(tools[0].name == "get_weather");
    assert(tools[1].name == "deploy_service");
    assert(tools[2].name == "sha256_file");
    assert(cf_find_tool_param_type(tools, "deploy_service", "replicas") == "integer");
    assert(cf_find_tool_param_type(tools, "deploy_service", "ports") == "array");
    assert(cf_find_tool_param_type(tools, "deploy_service", "version_code") == "string");

    assert(parse_tool_choice("").mode == ToolChoiceMode::Auto);
    assert(parse_tool_choice("null").mode == ToolChoiceMode::Auto);
    assert(parse_tool_choice("\"auto\"").mode == ToolChoiceMode::Auto);
    assert(parse_tool_choice("\"none\"").mode == ToolChoiceMode::None);
    assert(parse_tool_choice("\"required\"").mode == ToolChoiceMode::Required);
    auto spec = parse_tool_choice("{\"type\":\"function\",\"function\":{\"name\":\"sha256_file\"}}");
    assert(spec.mode == ToolChoiceMode::Specific && spec.function_name == "sha256_file");

    // Structured messages: content:null + tool_calls (string args & object args) + role:"tool" (tool_call_id only) + image_url
    std::string req_body = R"({
      "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": [
          {"type": "text", "text": "Inspect this"},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]},
        {"role": "assistant", "content": null, "reasoning_content": "Need weather", "tool_calls": [
          {"id": "call_abc", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\":\"Denver, CO\",\"unit\":\"fahrenheit\"}"}},
          {"id": "call_def", "type": "function", "function": {"name": "sha256_file", "arguments": {"path": "/etc/hosts"}}}
        ]},
        {"role": "tool", "tool_call_id": "call_abc", "content": "{\"temp_f\":68}"},
        {"role": "tool", "tool_call_id": "call_def", "name": "sha256_file", "content": "deadbeef"}
      ]
    })";
    std::vector<std::string> imgs;
    auto msgs = parse_chat_messages(req_body, &imgs);
    assert(msgs.size() == 5);
    assert(imgs.size() == 1 && imgs[0] == "data:image/png;base64,AAAA");
    assert(msgs[1].content.find("<|oro_img_marker|>") != std::string::npos);
    assert(msgs[2].role == "assistant" && msgs[2].content.empty());
    assert(msgs[2].reasoning_content == "Need weather");
    assert(msgs[2].tool_calls.size() == 2);
    assert(msgs[2].tool_calls[0].id == "call_abc" && msgs[2].tool_calls[0].name == "get_weather");
    assert(msgs[2].tool_calls[1].id == "call_def" && msgs[2].tool_calls[1].name == "sha256_file");
    assert(msgs[3].role == "tool" && msgs[3].name.empty() && msgs[3].tool_call_id == "call_abc");
    assert(cf_resolve_tool_msg_name(msgs, 3) == "get_weather");
    assert(cf_resolve_tool_msg_name(msgs, 4) == "sha256_file");

    printf("[PASS] Suite 2: OpenAI tools / tool_choice / structured messages + multimodal parsing\n");
}

static void test_muse_atem_formatting_and_parsing() {
    BpeTokenizer muse = make_synth_muse_tok();
    ModelConfig C;
    auto tools = parse_tools_array(sample_tools_json());

    // 1. Prompt formatting: tools active vs tool_choice:"none" vs role:"tool" round-trip
    std::vector<ChatMessage> hist = {
        {"user", "What is the weather in Denver and hash of /etc/hosts?", "", "", "", {}},
        {"assistant", "Checking both.", "Plan calls", "", "", {
            {"call_1", "get_weather", "{\"location\":\"Denver, CO\",\"unit\":\"fahrenheit\"}"},
            {"call_2", "sha256_file", "{\"path\":\"/etc/hosts\"}"}
        }},
        {"tool", "{\"temp_f\": 68}", "", "", "call_1", {}},
        {"tool", "abc123", "", "sha256_file", "call_2", {}},
    };
    std::string p_auto = format_chat_msgs_ex(muse, C, hist, tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, false, -1);
    assert(p_auto.find("<atem:function_calls>") != std::string::npos);
    assert(p_auto.find("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".") != std::string::npos);
    assert(p_auto.find("<|start|>assistant to=self<|message|>Plan calls<|eom|>") != std::string::npos);
    assert(p_auto.find("<|start|>assistant to=commentary<|message|>Checking both.<|eom|>") != std::string::npos);
    assert(p_auto.find("<|start|>assistant to=get_weather<|message|><atem:function_calls>") != std::string::npos);
    assert(p_auto.find("<atem:parameter name=\"location\">Denver, CO</atem:parameter>") != std::string::npos);
    assert(p_auto.find("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n{\"temp_f\": 68}\n</tool_output><|eot|>") != std::string::npos);
    assert(p_auto.find("<|start|>tool sha256_file<|message|><tool_output name=\"sha256_file\">\nabc123\n</tool_output><|eot|>") != std::string::npos);
    assert(p_auto.size() >= 18 && p_auto.substr(p_auto.size() - 18) == "<|start|>assistant");

    // tool_choice:"none" suppresses Atem tool block & falls back to standard to=user prompt
    std::string p_none = format_chat_msgs_ex(muse, C, {{"user", "Hi", "", "", "", {}}}, tools, ToolChoiceSpec{ToolChoiceMode::None, ""}, false, -1);
    assert(p_none.find("<atem:function_calls>") == std::string::npos);
    assert(p_none.find("<|start|>assistant to=user<|message|>") != std::string::npos);

    // tool_choice:"required" & specific function
    std::string p_req = format_chat_msgs_ex(muse, C, {{"user", "Hi", "", "", "", {}}}, tools, ToolChoiceSpec{ToolChoiceMode::Required, ""}, false, -1);
    assert(p_req.find("must invoke at least one") != std::string::npos);
    std::string p_spec = format_chat_msgs_ex(muse, C, {{"user", "Hi", "", "", "", {}}}, tools, ToolChoiceSpec{ToolChoiceMode::Specific, "sha256_file"}, false, 0);
    assert(p_spec.find("must invoke the tool \"sha256_file\"") != std::string::npos);
    const std::string exp_tail = "<|start|>assistant to=sha256_file<|message|>";
    assert(p_spec.size() >= exp_tail.size() && p_spec.compare(p_spec.size() - exp_tail.size(), exp_tail.size(), exp_tail) == 0);

    // 2. Single tool call + to=self reasoning + to=commentary separation
    std::string raw_single =
        " to=self<|message|>Need get_weather. Note: do not execute <atem:invoke name=\"fake\"></atem:invoke> inside self!<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking weather in Austin, TX.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"location\">Austin, TX</atem:parameter>\n"
        "<atem:parameter name=\"unit\">fahrenheit</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>";
    auto o1 = parse_muse_assistant_output(raw_single, tools);
    assert(o1.reasoning.find("Need get_weather.") != std::string::npos);
    assert(o1.content == "Checking weather in Austin, TX.");
    assert(o1.tool_calls.size() == 1); // fake invoke inside to=self MUST NOT be extracted!
    assert(o1.tool_calls[0].id.rfind("call_", 0) == 0);
    assert(o1.tool_calls[0].name == "get_weather");
    assert(cf_is_valid_json_value(o1.tool_calls[0].arguments));
    std::string loc, unit;
    assert(parse_json_string_field(o1.tool_calls[0].arguments, "location", loc) && loc == "Austin, TX");
    assert(parse_json_string_field(o1.tool_calls[0].arguments, "unit", unit) && unit == "fahrenheit");

    // 3. Parallel multi-tool call (separate messages) + nested JSON & strict scalar typing
    std::string raw_multi =
        " to=self<|message|>Run deploy_service and sha256_file.<|eom|>"
        "<|start|>assistant to=deploy_service<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"deploy_service\">\n"
        "<atem:parameter name=\"service\">api-gateway</atem:parameter>\n"
        "<atem:parameter name=\"replicas\">3</atem:parameter>\n"
        "<atem:parameter name=\"threshold\">0.95</atem:parameter>\n"
        "<atem:parameter name=\"enabled\">true</atem:parameter>\n"
        "<atem:parameter name=\"version_code\">04</atem:parameter>\n"
        "<atem:parameter name=\"ports\">[8080, 8443]</atem:parameter>\n"
        "<atem:parameter name=\"env\">{\"LOG_LEVEL\": \"debug\", \"REGION\": \"us-east-1\"}</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
        "<|start|>assistant to=sha256_file<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"sha256_file\">\n"
        "<atem:parameter name=\"path\">/var/quarantine/drop_04</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>";
    auto o2 = parse_muse_assistant_output(raw_multi, tools);
    assert(o2.content.empty());
    assert(o2.tool_calls.size() == 2);
    assert(o2.tool_calls[0].id != o2.tool_calls[1].id);
    assert(o2.tool_calls[0].name == "deploy_service");
    int rep = 0; double thr = 0.0; bool en = false; std::string vc, ports_raw, env_raw;
    assert(parse_json_int_field(o2.tool_calls[0].arguments, "replicas", rep) && rep == 3);
    assert(parse_json_double_field(o2.tool_calls[0].arguments, "threshold", thr) && thr > 0.94 && thr < 0.96);
    assert(parse_json_bool_field(o2.tool_calls[0].arguments, "enabled", en) && en == true);
    assert(parse_json_string_field(o2.tool_calls[0].arguments, "version_code", vc) && vc == "04");
    assert(parse_json_raw_field(o2.tool_calls[0].arguments, "ports", ports_raw) && ports_raw == "[8080, 8443]");
    assert(parse_json_raw_field(o2.tool_calls[0].arguments, "env", env_raw) && cf_is_valid_json_value(env_raw));
    assert(o2.tool_calls[1].name == "sha256_file");
    std::string p2;
    assert(parse_json_string_field(o2.tool_calls[1].arguments, "path", p2) && p2 == "/var/quarantine/drop_04");

    // Non-streaming JSON message shape when content is empty + tool_calls present -> content MUST be null
    std::string msg_j = format_oai_assistant_message_json(o2);
    assert(cf_is_valid_json_value(msg_j));
    assert(msg_j.find("\"content\":null") != std::string::npos);
    assert(msg_j.find("\"tool_calls\":[") != std::string::npos);

    // 4. Restraint (to=self + to=user / to=final, zero tool calls)
    std::string raw_restraint =
        " to=self<|message|>Simple derivative, no tools.<|eom|>"
        "<|start|>assistant to=final<|message|>3x^2 + 2<|eot|>";
    auto o3 = parse_muse_assistant_output(raw_restraint, tools);
    assert(o3.tool_calls.empty());
    assert(o3.reasoning == "Simple derivative, no tools.");
    assert(o3.content == "3x^2 + 2");

    // 5. Malformed <atem:function_calls> (unclosed invoke, unclosed parameter, empty name)
    std::string raw_malformed =
        " to=self<|message|>Trying.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"location\">Austin</atem:parameter>\n"
        "<atem:parameter name=\"unit\">unclosed"
        "</atem:function_calls><|eot|>";
    auto o4 = parse_muse_assistant_output(raw_malformed, tools);
    assert(o4.tool_calls.empty());

    std::string raw_empty_name =
        " to=tool<|message|><atem:function_calls><atem:invoke name=\"\"></atem:invoke></atem:function_calls><|eot|>";
    auto o5 = parse_muse_assistant_output(raw_empty_name, tools);
    assert(o5.tool_calls.empty());

    // SQL / XML-like characters inside parameter body preserved verbatim
    std::string raw_sql =
        " to=run_sql<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"run_sql\">\n"
        "<atem:parameter name=\"query\">SELECT * FROM t WHERE a < 5 AND b > 2</atem:parameter>\n"
        "<atem:parameter name=\"read_only\">true</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    auto o6 = parse_muse_assistant_output(raw_sql, {});
    assert(o6.tool_calls.size() == 1);
    std::string qstr; bool ro = false;
    assert(parse_json_string_field(o6.tool_calls[0].arguments, "query", qstr) && qstr == "SELECT * FROM t WHERE a < 5 AND b > 2");
    assert(parse_json_bool_field(o6.tool_calls[0].arguments, "read_only", ro) && ro == true);

    // Verify unified dispatcher + muse_started_recipient_for_prompt
    assert(muse_started_recipient_for_prompt(muse, tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, false, -1).empty());
    assert(muse_started_recipient_for_prompt(muse, tools, ToolChoiceSpec{ToolChoiceMode::None, ""}, false, -1) == "user");
    assert(muse_started_recipient_for_prompt(muse, tools, ToolChoiceSpec{ToolChoiceMode::None, ""}, true, -1) == "self");
    assert(muse_started_recipient_for_prompt(muse, tools, ToolChoiceSpec{ToolChoiceMode::Specific, "sha256_file"}, false, 0) == "sha256_file");
    auto u_out = parse_assistant_output(raw_single, true, true, false, tools, "");
    assert(u_out.has_tool_calls() && u_out.tool_calls.size() == 1 && u_out.content == "Checking weather in Austin, TX.");
    std::string raw_no_tools = "Thinking privately.<|eom|><|start|>assistant to=commentary<|message|>Interim.<|eom|><|start|>assistant to=final<|message|>3x^2 + 2<|eot|>";
    auto u_none = parse_assistant_output(raw_no_tools, true, false, true, tools, "self");
    assert(!u_none.has_tool_calls());
    assert(u_none.reasoning == "Thinking privately.");
    assert(u_none.content.find("Interim.") != std::string::npos);
    assert(u_none.content.find("3x^2 + 2") != std::string::npos);

    // Whitespace-only empty parameters schema "{   }" must still produce valid JSON schema in Muse prompt
    auto empty_param_tools = parse_tools_array(R"([{"type":"function","function":{"name":"ping","description":"Ping","parameters":{   }}}])");
    assert(empty_param_tools.size() == 1);
    std::string fl = cf_muse_fn_line(empty_param_tools[0]);
    assert(cf_is_valid_json_value(trim_ws(fl)));

    printf("[PASS] Suite 3: Muse Harmony/Atem formatting, single/multi/nested/restraint/malformed parsing\n");
}

static void test_qwen_formatting_and_parsing() {
    auto tools = parse_tools_array(sample_tools_json());

    // 1. Qwen3 Hermes JSON formatting + grouped <tool_response> round-trip
    BpeTokenizer q3 = make_synth_qwen_tok(false);
    ModelConfig C3; C3.model_type = "qwen3"; C3.supports_thinking = true;
    std::vector<ChatMessage> hist = {
        {"user", "Weather in Denver and hash /etc/hosts", "", "", "", {}},
        {"assistant", "", "Think first", "", "", {
            {"call_1", "get_weather", "{\"location\":\"Denver, CO\",\"unit\":\"fahrenheit\"}"},
            {"call_2", "sha256_file", "{\"path\":\"/etc/hosts\"}"}
        }},
        {"tool", "{\"temp_f\":68}", "", "get_weather", "call_1", {}},
        {"tool", "deadbeef", "", "sha256_file", "call_2", {}},
    };
    std::string p3 = format_chat_msgs_ex(q3, C3, hist, tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, true, -1);
    assert(p3.find("<tools>\n") != std::string::npos);
    assert(p3.find("{\"name\": <function-name>, \"arguments\": <args-json-object>}") != std::string::npos);
    assert(p3.find("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\":\"Denver, CO\",\"unit\":\"fahrenheit\"}}\n</tool_call>") != std::string::npos);
    assert(p3.find("<|im_start|>user\n<tool_response>\n{\"temp_f\":68}\n</tool_response>\n<tool_response>\ndeadbeef\n</tool_response><|im_end|>\n") != std::string::npos);

    // 2. Qwen4 native XML formatting + <|im_start|>tool round-trip
    BpeTokenizer q4 = make_synth_qwen_tok(true);
    ModelConfig C4; C4.model_type = "qwen4exp"; C4.supports_thinking = true;
    std::string p4 = format_chat_msgs_ex(q4, C4, hist, tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, true, -1);
    assert(p4.find("<function={function-name}>") != std::string::npos);
    assert(p4.find("<function=get_weather>\n<parameter=location>\nDenver, CO\n</parameter>") != std::string::npos);
    assert(p4.find("<|im_start|>tool\n{\"temp_f\":68}\n<|im_end|>\n") != std::string::npos);

    // 3. Single Hermes JSON <tool_call> + <think> separation (ignore <tool_call> mentioned inside <think>)
    std::string raw_q3_single =
        "Plan: I could emit <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call> later.\n</think>\n\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Austin, TX\", \"unit\": \"fahrenheit\"}}\n</tool_call><|im_end|>";
    auto r1 = parse_qwen_assistant_output(raw_q3_single, tools, true);
    assert(r1.reasoning.find("Plan:") != std::string::npos);
    assert(r1.content.empty());
    assert(r1.tool_calls.size() == 1);
    assert(r1.tool_calls[0].name == "get_weather");
    std::string loc;
    assert(parse_json_string_field(r1.tool_calls[0].arguments, "location", loc) && loc == "Austin, TX");

    // 4. Multi/parallel Hermes JSON (one object args + one stringified args)
    std::string raw_q3_multi =
        "<think>Two calls needed.</think>\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Tokyo\", \"unit\": \"celsius\"}}\n</tool_call>\n"
        "<tool_call>\n{\"name\": \"sha256_file\", \"arguments\": \"{\\\"path\\\":\\\"/etc/hosts\\\"}\"}\n</tool_call>";
    auto r2 = parse_qwen_assistant_output(raw_q3_multi, tools, false);
    assert(r2.reasoning == "Two calls needed.");
    assert(r2.content.empty());
    assert(r2.tool_calls.size() == 2);
    assert(r2.tool_calls[0].id != r2.tool_calls[1].id);
    assert(r2.tool_calls[0].name == "get_weather");
    assert(r2.tool_calls[1].name == "sha256_file");
    std::string hp;
    assert(parse_json_string_field(r2.tool_calls[1].arguments, "path", hp) && hp == "/etc/hosts");

    // 5. Qwen4 native XML <tool_call><function=...><parameter=...> single + multi + nested JSON
    std::string raw_q4_xml =
        "Let me deploy and hash.\n</think>\n"
        "<tool_call>\n<function=deploy_service>\n"
        "<parameter=service>\napi-gateway\n</parameter>\n"
        "<parameter=replicas>\n3\n</parameter>\n"
        "<parameter=ports>\n[8080, 8443]\n</parameter>\n"
        "<parameter=env>\n{\"LOG_LEVEL\":\"debug\"}\n</parameter>\n"
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=sha256_file>\n<parameter=path>\n/var/quarantine/drop_04\n</parameter>\n</function>\n</tool_call>";
    auto r3 = parse_qwen_assistant_output(raw_q4_xml, tools, true);
    assert(r3.reasoning == "Let me deploy and hash.");
    assert(r3.content.empty());
    assert(r3.tool_calls.size() == 2);
    assert(r3.tool_calls[0].name == "deploy_service");
    int rep = 0; std::string ports_raw;
    assert(parse_json_int_field(r3.tool_calls[0].arguments, "replicas", rep) && rep == 3);
    assert(parse_json_raw_field(r3.tool_calls[0].arguments, "ports", ports_raw) && ports_raw == "[8080, 8443]");
    assert(r3.tool_calls[1].name == "sha256_file");
    std::string fp;
    assert(parse_json_string_field(r3.tool_calls[1].arguments, "path", fp) && fp == "/var/quarantine/drop_04");

    // 6. Malformed <tool_call> (invalid JSON, non-object args, unclosed tag)
    std::string raw_q_bad =
        "<tool_call>{not valid json}</tool_call>"
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":123}</tool_call>"
        "<tool_call>{\"name\":\"unclosed\"";
    auto r4 = parse_qwen_assistant_output(raw_q_bad, tools, false);
    assert(r4.tool_calls.empty());
    assert(!r4.content.empty());

    printf("[PASS] Suite 4: Qwen3 Hermes JSON & Qwen4 XML formatting + single/multi/thinking/malformed parsing\n");
}

static void run_stream_chunk_sizes(bool is_muse, bool think_started, const std::vector<ToolDef>& tools,
                                   const std::string& raw, const std::string& expected_reason,
                                   const std::string& expected_content, size_t expected_calls) {
    for (size_t step : {size_t(1), size_t(3), size_t(7), size_t(64), raw.size()}) {
        ChatStreamParser sp(is_muse, true, think_started, tools, "");
        std::string acc_r, acc_c;
        std::vector<ToolCall> acc_tc;
        for (size_t i = 0; i < raw.size(); i += step) {
            auto d = sp.push(raw.substr(i, std::min(step, raw.size() - i)));
            acc_r += d.reasoning;
            acc_c += d.content;
            for (auto& c : d.tool_calls) acc_tc.push_back(std::move(c));
        }
        auto fin = sp.finish();
        acc_r += fin.reasoning;
        acc_c += fin.content;
        for (auto& c : fin.tool_calls) acc_tc.push_back(std::move(c));

        assert(trim_ws(acc_r) == expected_reason);
        assert(trim_ws(acc_c) == expected_content);
        assert(acc_tc.size() == expected_calls);
        for (const auto& tc : acc_tc) {
            assert(tc.id.rfind("call_", 0) == 0);
            assert(cf_is_valid_json_value(tc.arguments));
        }
    }
}

static void test_streaming_and_sse_delta_tool_calls() {
    auto tools = parse_tools_array(sample_tools_json());

    // 1. Muse streaming (1-byte, 3-byte, 7-byte, 64-byte, full): self + commentary + 2 parallel Atem calls
    std::string muse_stream =
        " to=self<|message|>Plan two calls.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Running both tools now.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"location\">Tokyo</atem:parameter>\n"
        "<atem:parameter name=\"unit\">celsius</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=sha256_file<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"sha256_file\">\n"
        "<atem:parameter name=\"path\">/var/quarantine/drop_04</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    run_stream_chunk_sizes(true, false, tools, muse_stream, "Plan two calls.", "Running both tools now.", 2);

    // 2. Muse restraint streaming (self + final)
    std::string muse_restraint =
        " to=self<|message|>No tools needed.<|eom|>"
        "<|start|>assistant to=final<|message|>The answer is 42.<|eot|>";
    run_stream_chunk_sizes(true, false, tools, muse_restraint, "No tools needed.", "The answer is 42.", 0);

    // 3. Qwen3 Hermes streaming (1-byte..full): think + 2 parallel JSON tool calls -> ZERO stray newlines in content!
    std::string qwen3_stream =
        "Thinking about both tools.\n</think>\n\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Reykjavik\", \"unit\": \"celsius\"}}\n</tool_call>\n"
        "<tool_call>\n{\"name\": \"sha256_file\", \"arguments\": {\"path\": \"/etc/hosts\"}}\n</tool_call><|im_end|>";
    run_stream_chunk_sizes(false, true, tools, qwen3_stream, "Thinking about both tools.", "", 2);

    // 4. Qwen4 XML streaming (1-byte..full): think + XML tool call
    std::string qwen4_stream =
        "Deploy now.</think>\n"
        "<tool_call>\n<function=deploy_service>\n"
        "<parameter=service>\napi-gateway\n</parameter>\n"
        "<parameter=replicas>\n3\n</parameter>\n"
        "<parameter=ports>\n[8080, 8443]\n</parameter>\n"
        "<parameter=env>\n{\"REGION\":\"us-east-1\"}\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>";
    run_stream_chunk_sizes(false, true, tools, qwen4_stream, "Deploy now.", "", 1);

    // 4b. Malformed Muse streaming (>120 bytes after <|start|>assistant with missing <|message|>) — must terminate cleanly!
    {
        std::string broken_hdr = "<|start|>assistant " + std::string(140, 'x');
        ChatStreamParser sp(true, true, false, tools, "");
        std::string acc_c;
        for (size_t i = 0; i < broken_hdr.size(); i += 5) {
            auto d = sp.push(broken_hdr.substr(i, std::min<size_t>(5, broken_hdr.size() - i)));
            acc_c += d.content;
        }
        acc_c += sp.finish().content;
        assert(acc_c == std::string(140, 'x'));
    }

    // 4c. Malformed streaming (unclosed <tool_call> & unclosed <atem:invoke> inside to=user)
    {
        ChatStreamParser sp_q(false, true, false, tools, "");
        std::string broken_q = "Hi <tool_call>{\"name\":\"get_weather\"";
        std::string c; std::vector<ToolCall> tcs;
        for (char ch : broken_q) {
            auto d = sp_q.push(std::string(1, ch));
            c += d.content;
            for (auto& x : d.tool_calls) tcs.push_back(std::move(x));
        }
        auto f = sp_q.finish();
        c += f.content;
        for (auto& x : f.tool_calls) tcs.push_back(std::move(x));
        assert(tcs.empty());
        assert(c.find("Hi ") != std::string::npos);

        ChatStreamParser sp_m(true, true, false, tools, "");
        std::string broken_m = " to=user<|message|>Example <atem:invoke name=\"broken\">unclosed<|eot|>";
        std::string cm; std::vector<ToolCall> tcm;
        for (char ch : broken_m) {
            auto d = sp_m.push(std::string(1, ch));
            cm += d.content;
            for (auto& x : d.tool_calls) tcm.push_back(std::move(x));
        }
        auto fm = sp_m.finish();
        cm += fm.content;
        for (auto& x : fm.tool_calls) tcm.push_back(std::move(x));
        assert(tcm.empty());
        assert(cm.find("Example ") != std::string::npos);
    }

    // 5. SSE delta.tool_calls formatting, valid JSON per event, and UTF-8-safe argument chunk reassembly
    ToolCall long_tc;
    long_tc.id = cf_next_tool_call_id();
    long_tc.name = "deploy_service";
    long_tc.arguments =
        "{\"service\":\"api-gateway-café-日本語\",\"replicas\":3,\"ports\":[8080,8443],"
        "\"env\":{\"LOG_LEVEL\":\"debug\",\"REGION\":\"us-east-1\",\"NOTE\":\"multi-chunk-utf8-✓-🚀\"}}";
    std::string tail = ",\"finish_reason\":null}],\"orochi_tps\":42.00}\n\n";
    auto evs = format_oai_sse_tool_call_events("muse-glimmer-1.5", long_tc, 0, true, tail);
    assert(evs.size() >= 3); // header + >=2 argument chunks

    std::string reassembled_args;
    std::string seen_id, seen_name;
    for (size_t i = 0; i < evs.size(); ++i) {
        const std::string& ev = evs[i];
        assert(ev.rfind("data: ", 0) == 0);
        assert(ev.size() >= 8 && ev.substr(ev.size() - 2) == "\n\n");
        std::string payload = ev.substr(6, ev.size() - 8);
        assert(cf_is_valid_json_value(payload));
        std::string choices_raw;
        assert(parse_json_raw_field(payload, "choices", choices_raw));
        // Extract delta.tool_calls[0].function.arguments from payload
        size_t dp = payload.find("\"delta\":");
        assert(dp != std::string::npos);
        size_t tcs_p = payload.find("\"tool_calls\":[", dp);
        assert(tcs_p != std::string::npos);
        size_t obj_p = tcs_p + 14;
        size_t obj_end = obj_p;
        assert(cf_skip_json_value(payload, obj_end, 0));
        std::string tc_obj = payload.substr(obj_p, obj_end - obj_p);
        int idx_v = -1;
        assert(parse_json_int_field(tc_obj, "index", idx_v) && idx_v == 0);
        std::string fn_raw;
        assert(parse_json_raw_field(tc_obj, "function", fn_raw));
        std::string arg_part;
        assert(parse_json_string_field(fn_raw, "arguments", arg_part));
        if (i == 0) {
            std::string type_s;
            assert(parse_json_string_field(tc_obj, "id", seen_id) && seen_id == long_tc.id);
            assert(parse_json_string_field(tc_obj, "type", type_s) && type_s == "function");
            assert(parse_json_string_field(fn_raw, "name", seen_name) && seen_name == "deploy_service");
            assert(arg_part.empty());
        } else {
            reassembled_args += arg_part;
        }
    }
    assert(reassembled_args == long_tc.arguments);
    assert(cf_is_valid_json_value(reassembled_args));

    // Verify uniqueness across 100 generated tool call IDs
    std::set<std::string> ids;
    for (int i = 0; i < 100; ++i) {
        std::string id = cf_next_tool_call_id();
        assert(id.rfind("call_", 0) == 0);
        assert(ids.insert(id).second);
    }

    printf("[PASS] Suite 5: Streaming ChatStreamParser (1B..full) & SSE delta.tool_calls UTF-8 reassembly\n");
}

static void test_reasoning_effort_and_tool_replay_cache() {
    // 1. OpenAI / OMP "reasoning_effort" mapping
    struct EffortCase { const char* json; bool exp_think; int exp_rs; };
    const EffortCase cases[] = {
        { R"({"reasoning_effort":"none"})",    false, 0  },
        { R"({"reasoning_effort":"off"})",     false, 0  },
        { R"({"reasoning_effort":"minimal"})", true,  2  },
        { R"({"reasoning_effort":"low"})",     true,  4  },
        { R"({"reasoning_effort":"medium"})",  true,  6  },
        { R"({"reasoning_effort":"HIGH"})",    true,  8  },
        { R"({"reasoning_effort":"xhigh"})",   true,  10 },
        { R"({"reasoning_effort":"max"})",     true,  10 },
        // Explicit reasoning_strength overrides reasoning_effort
        { R"({"reasoning_effort":"minimal","reasoning_strength":9})", true, 9 },
        { R"({"reasoning_effort":"high","reasoning_strength":"off"})", false, 0 },
        // Explicit enable_thinking overrides reasoning_effort toggle
        { R"({"reasoning_effort":"high","enable_thinking":false})", false, -1 },
        { R"({"reasoning_effort":"none","enable_thinking":true})",  true,  -1 },
        { R"({"reasoning_effort":"low","enable_thinking":true})",   true,  4  },
        // Missing / unknown falls back cleanly
        { R"({"model":"heretic-q8"})",         false, -1 },
        { R"({"reasoning_effort":"bogus"})",   false, -1 },
    };
    for (const auto& c : cases) {
        bool th = false; int rs = -1;
        parse_reasoning_params(c.json, th, rs);
        assert(th == c.exp_think);
        assert(rs == c.exp_rs);
    }

    // 2. Multi-turn rich tool-call prefix cache matching (exact + stripped reasoning_content + mismatch rejection)
    std::vector<ChatMessage> cached = {
        {"system", "You are a defensive auditor.", "", "", "", {}},
        {"user", "Inspect files.", "", "", "", {}},
        {"assistant", "Auditing now.", "Need to read 2 files.", "", "", {
            {"call_1", "read", "{\"path\":\"a.py\"}"},
            {"call_2", "grep", "{\"pattern\":\"foo\",\"path\":\"b.py\"}"}
        }},
    };
    std::vector<ChatMessage> req_same = cached;
    req_same.push_back({"tool", "file a", "", "", "call_1", {}});
    req_same.push_back({"tool", "match b", "", "", "call_2", {}});
    assert(chat_messages_match_for_cache(req_same, cached));

    // Client stripped reasoning_content on replay -> MUST still match cached KV prefix!
    std::vector<ChatMessage> req_stripped_rc = req_same;
    req_stripped_rc[2].reasoning_content.clear();
    assert(chat_messages_match_for_cache(req_stripped_rc, cached));

    // Client mutated assistant tool arguments -> MUST NOT match!
    std::vector<ChatMessage> req_mut_args = req_same;
    req_mut_args[2].tool_calls[0].arguments = "{\"path\":\"OTHER.py\"}";
    assert(!chat_messages_match_for_cache(req_mut_args, cached));

    // Client injected bogus reasoning_content when cached had none -> MUST NOT match!
    std::vector<ChatMessage> cached_no_rc = cached;
    cached_no_rc[2].reasoning_content.clear();
    assert(!chat_messages_match_for_cache(req_same, cached_no_rc));

    // 3. format_chat_suffix_ex for Muse (resolves tool_call_id -> name across cache boundary!)
    auto tools = parse_tools_array(sample_tools_json());
    BpeTokenizer muse = make_synth_muse_tok();
    ModelConfig Cm; Cm.model_type = "llama";
    std::string sfx_m;
    assert(format_chat_suffix_ex(muse, Cm, req_same, cached.size(), tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, true, 6, false, sfx_m));
    assert(sfx_m.rfind("<|eot|><|start|>tool read<|message|><tool_output name=\"read\">\nfile a\n</tool_output><|eot|>", 0) == 0);
    assert(sfx_m.find("<|start|>tool grep<|message|><tool_output name=\"grep\">\nmatch b\n</tool_output><|eot|><|start|>assistant") != std::string::npos);

    // prev_ended_with_eos=true avoids duplicate <|eot|>
    std::string sfx_m2;
    assert(format_chat_suffix_ex(muse, Cm, req_same, cached.size(), tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, true, 6, true, sfx_m2));
    assert(sfx_m2.rfind("<|start|>tool read<|message|>", 0) == 0);

    // 4. format_chat_suffix_ex for Qwen3 & Qwen4
    BpeTokenizer q3 = make_synth_qwen_tok(false);
    ModelConfig C3; C3.model_type = "qwen3"; C3.supports_thinking = true;
    std::string sfx_q3;
    assert(format_chat_suffix_ex(q3, C3, req_same, cached.size(), tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, true, -1, false, sfx_q3));
    assert(sfx_q3.rfind("<|im_end|>\n<|im_start|>user\n<tool_response>\nfile a\n</tool_response>\n<tool_response>\nmatch b\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n", 0) == 0);

    BpeTokenizer q4 = make_synth_qwen_tok(true);
    ModelConfig C4; C4.model_type = "qwen4exp"; C4.supports_thinking = true;
    std::string sfx_q4;
    assert(format_chat_suffix_ex(q4, C4, req_same, cached.size(), tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, false, -1, true, sfx_q4));
    assert(sfx_q4.rfind("\n<|im_start|>tool\nfile a\n<|im_end|>\n<|im_start|>tool\nmatch b\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", 0) == 0);

    printf("[PASS] Suite 6: OpenAI reasoning_effort mapping & rich tool-call replay prefix-cache suffix\n");
}

static void test_v271_chat_template_kwargs_and_unclosed_think_recovery() {
    auto tools = parse_tools_array(sample_tools_json());

    // 1. Nested chat_template_kwargs.enable_thinking / .think + explicit flag precedence
    struct CtkCase { const char* json; bool exp_think; int exp_rs; bool exp_explicit; };
    const CtkCase ctk_cases[] = {
        { R"({"chat_template_kwargs":{"enable_thinking":true}})",                       true,  -1, true  },
        { R"({"chat_template_kwargs":{"enable_thinking":false}})",                      false, -1, true  },
        { R"({"chat_template_kwargs":{"think":true}})",                                 true,  -1, true  },
        { R"({"chat_template_kwargs":{"enable_thinking":true},"enable_thinking":false})", false, -1, true },
        { R"({"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"high"})", true, 8, true },
        { R"({"chat_template_kwargs":{"other":123}})",                                  false, -1, false },
        { R"({"model":"dory2-24b-a5b"})",                                               false, -1, false },
        { R"({"reasoning_effort":"bogus"})",                                            false, -1, false },
    };
    for (const auto& c : ctk_cases) {
        bool th = false; int rs = -1; bool exp = false;
        parse_reasoning_params(c.json, th, rs, &exp);
        assert(th == c.exp_think);
        assert(rs == c.exp_rs);
        assert(exp == c.exp_explicit);
    }

    // 2. Non-streaming: valid XML & JSON <tool_call> inside unclosed <think> is recovered cleanly
    std::string unclosed_xml =
        "Let me check the file hash right away.\n"
        "<tool_call>\n<function=sha256_file>\n<parameter=path>\n/var/quarantine/drop_04\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ux = parse_qwen_assistant_output(unclosed_xml, tools, true);
    assert(ux.reasoning == "Let me check the file hash right away.");
    assert(ux.content.empty());
    assert(ux.tool_calls.size() == 1);
    assert(ux.tool_calls[0].name == "sha256_file");
    std::string p_val;
    assert(parse_json_string_field(ux.tool_calls[0].arguments, "path", p_val) && p_val == "/var/quarantine/drop_04");

    // 3. Non-streaming: parallel <tool_call>s after prose mentioning <tool_call> inside unclosed <think>
    std::string unclosed_prose_then_parallel =
        "I should use <tool_call> syntax here.\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Denver\", \"unit\": \"fahrenheit\"}}\n</tool_call>\n"
        "<tool_call>\n<function=sha256_file>\n<parameter=path>\n/etc/hosts\n</parameter>\n</function>\n</tool_call>";
    auto up = parse_qwen_assistant_output(unclosed_prose_then_parallel, tools, true);
    assert(up.reasoning == "I should use <tool_call> syntax here.");
    assert(up.content.empty());
    assert(up.tool_calls.size() == 2);
    assert(up.tool_calls[0].name == "get_weather");
    assert(up.tool_calls[1].name == "sha256_file");

    // 4. Non-streaming: prose mentioning <tool_call> inside unclosed <think> with NO valid call -> stays in reasoning!
    std::string unclosed_prose_only =
        "I might emit a <tool_call> later if needed, still thinking about architecture...";
    auto uo = parse_qwen_assistant_output(unclosed_prose_only, tools, true);
    assert(uo.reasoning == unclosed_prose_only);
    assert(uo.content.empty());
    assert(uo.tool_calls.empty());

    // 5. Streaming (1-byte..full): unclosed <think> + valid <tool_call> + <|im_end|> AND without <|im_end|>
    run_stream_chunk_sizes(false, true, tools, unclosed_xml, "Let me check the file hash right away.", "", 1);
    run_stream_chunk_sizes(false, true, tools, unclosed_prose_then_parallel, "I should use <tool_call> syntax here.", "", 2);
    run_stream_chunk_sizes(false, true, tools, unclosed_prose_only, unclosed_prose_only, "", 0);

    // 6. Streaming (1-byte..full): draft <tool_call> INSIDE properly closed <think>...</think> MUST NOT fire!
    std::string closed_draft_then_real =
        "Draft: <tool_call>\n{\"name\":\"sha256_file\",\"arguments\":{\"path\":\"/fake\"}}\n</tool_call>\n</think>\n"
        "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"location\":\"Miami\",\"unit\":\"fahrenheit\"}}\n</tool_call><|im_end|>";
    run_stream_chunk_sizes(false, true, tools, closed_draft_then_real,
                           "Draft: <tool_call>\n{\"name\":\"sha256_file\",\"arguments\":{\"path\":\"/fake\"}}\n</tool_call>",
                           "", 1);
    {
        ChatStreamParser sp(false, true, true, tools, "");
        std::vector<ToolCall> got;
        for (char c : closed_draft_then_real) {
            auto d = sp.push(std::string(1, c));
            for (auto& tc : d.tool_calls) got.push_back(std::move(tc));
        }
        auto f = sp.finish();
        for (auto& tc : f.tool_calls) got.push_back(std::move(tc));
        assert(got.size() == 1 && got[0].name == "get_weather");
    }

    printf("[PASS] Suite 7: [v2.7.1] chat_template_kwargs.enable_thinking & unclosed-<think> <tool_call> recovery\n");
}

int main() {
    test_muse_bpe_multidigit_and_regressions();
    test_request_parsing_and_tool_choice();
    test_muse_atem_formatting_and_parsing();
    test_qwen_formatting_and_parsing();
    test_streaming_and_sse_delta_tool_calls();
    test_reasoning_effort_and_tool_replay_cache();
    test_v271_chat_template_kwargs_and_unclosed_think_recovery();
    printf("\nALL BLACKADDER v2.7.1 AGENT-TOOLS TESTS PASSED (ASan+UBSan clean)!\n");
    return 0;
}
