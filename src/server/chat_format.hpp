#pragma once
// chat_format.hpp — JSON parsing/escaping, multi-family chat templates, and token registration helpers
#include "../bpe_tokenizer.hpp"
#include "../model_config.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

static std::string json_escape(const std::string& s) {
    std::string o; o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o.push_back((char)c);
    }
    return o;
}

// RFC-3629 streaming UTF-8 validator/buffer.
// Holds 1-3 trailing incomplete multi-byte lead/continuation bytes until subsequent token(s)
// complete the codepoint; emits complete valid 1/2/3/4-byte sequences immediately; replaces
// invalid/orphaned/overlong/surrogate bytes with U+FFFD so output is always valid UTF-8.
class Utf8StreamBuffer {
public:
    std::string push(const std::string& chunk) {
        if (chunk.empty()) return {};
        pending_.append(chunk);
        std::string out;
        out.reserve(pending_.size());
        size_t i = 0;
        const size_t n = pending_.size();
        while (i < n) {
            const unsigned char b0 = (unsigned char)pending_[i];
            if (b0 <= 0x7Fu) {
                out.push_back((char)b0);
                ++i;
                continue;
            }
            // Orphan continuation (0x80..0xBF), overlong 2-byte lead (0xC0..0xC1), or >U+10FFFF lead (0xF5..0xFF)
            if (b0 < 0xC2u || b0 > 0xF4u) {
                out += "\xEF\xBF\xBD";
                ++i;
                continue;
            }
            const size_t need = (b0 <= 0xDFu) ? 2u : (b0 <= 0xEFu) ? 3u : 4u;
            const size_t avail = n - i;

            // Validate already-available continuation bytes immediately so invalid prefixes never stall.
            if (avail >= 2u) {
                const unsigned char b1 = (unsigned char)pending_[i + 1u];
                const bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu) :
                                   (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu) :
                                   (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu) :
                                   (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu) :
                                                   (b1 >= 0x80u && b1 <= 0xBFu);
                if (!b1_ok) {
                    out += "\xEF\xBF\xBD";
                    ++i;
                    continue;
                }
            }
            if (need >= 3u && avail >= 3u) {
                const unsigned char b2 = (unsigned char)pending_[i + 2u];
                if (b2 < 0x80u || b2 > 0xBFu) {
                    out += "\xEF\xBF\xBD";
                    ++i;
                    continue;
                }
            }
            if (need == 4u && avail >= 4u) {
                const unsigned char b3 = (unsigned char)pending_[i + 3u];
                if (b3 < 0x80u || b3 > 0xBFu) {
                    out += "\xEF\xBF\xBD";
                    ++i;
                    continue;
                }
            }

            if (avail < need) {
                break; // Hold valid incomplete 1-3 byte trailing prefix for next push()/finish()
            }
            out.append(pending_, i, need);
            i += need;
        }
        pending_.erase(0, i);
        return out;
    }

    std::string finish() {
        if (pending_.empty()) return {};
        pending_.clear();
        return "\xEF\xBF\xBD";
    }

    bool has_pending() const { return !pending_.empty(); }
    void reset() { pending_.clear(); }

private:
    std::string pending_;
};

static bool is_eos(const ModelConfig& C, int tok) {
    for (int e : C.eos_token_ids) if (e == tok) return true;
    return false;
}

static inline void cf_skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
}

static bool cf_skip_json_value(const std::string& s, size_t& p, int depth = 0) {
    if (depth > 32) return false;
    cf_skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '"') {
        std::string tmp;
        return BpeTokenizer::parse_json_str(s, p, tmp);
    }
    if (c == '{') {
        ++p;
        cf_skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (p < s.size()) {
            cf_skip_ws(s, p);
            std::string k;
            if (!BpeTokenizer::parse_json_str(s, p, k)) return false;
            cf_skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!cf_skip_json_value(s, p, depth + 1)) return false;
            cf_skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        ++p;
        cf_skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (p < s.size()) {
            if (!cf_skip_json_value(s, p, depth + 1)) return false;
            cf_skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            return false;
        }
        return false;
    }
    if (s.compare(p, 4, "true") == 0)  { p += 4; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
    if (s.compare(p, 4, "null") == 0)  { p += 4; return true; }
    // Number
    size_t st = p;
    if (c == '-') ++p;
    size_t dig_start = p;
    while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p;
    if (p == dig_start) return false;
    if (p < s.size() && s[p] == '.') {
        ++p;
        size_t f_start = p;
        while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p;
        if (p == f_start) return false;
    }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
        ++p;
        if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
        size_t e_start = p;
        while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p;
        if (p == e_start) return false;
    }
    return p > st;
}

static bool cf_is_strict_json_number(const std::string& s) {
    if (s.empty()) return false;
    size_t p = 0;
    if (s[p] == '-') {
        ++p;
        if (p >= s.size()) return false;
    }
    if (s[p] == '0') {
        ++p;
        if (p < s.size() && std::isdigit((unsigned char)s[p])) return false; // no leading zeros (e.g. "04")
    } else if (s[p] >= '1' && s[p] <= '9') {
        ++p;
        while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p;
    } else {
        return false;
    }
    if (p < s.size() && s[p] == '.') {
        ++p;
        size_t fs = p;
        while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p;
        if (p == fs) return false;
    }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
        ++p;
        if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
        size_t es = p;
        while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p;
        if (p == es) return false;
    }
    return p == s.size();
}

static bool cf_is_valid_json_value(const std::string& s) {
    size_t p = 0;
    cf_skip_ws(s, p);
    if (!cf_skip_json_value(s, p, 0)) return false;
    cf_skip_ws(s, p);
    return p == s.size();
}

static bool cf_parse_json_object_kv(const std::string& obj_json,
                                    std::vector<std::pair<std::string, std::string>>& out_kvs) {
    out_kvs.clear();
    size_t p = 0;
    cf_skip_ws(obj_json, p);
    if (p >= obj_json.size() || obj_json[p] != '{') return false;
    ++p;
    cf_skip_ws(obj_json, p);
    if (p < obj_json.size() && obj_json[p] == '}') {
        ++p; cf_skip_ws(obj_json, p);
        return p == obj_json.size();
    }
    while (p < obj_json.size()) {
        cf_skip_ws(obj_json, p);
        std::string key;
        if (!BpeTokenizer::parse_json_str(obj_json, p, key)) return false;
        cf_skip_ws(obj_json, p);
        if (p >= obj_json.size() || obj_json[p] != ':') return false;
        ++p;
        cf_skip_ws(obj_json, p);
        size_t vs = p;
        if (!cf_skip_json_value(obj_json, p, 1)) return false;
        out_kvs.push_back({std::move(key), obj_json.substr(vs, p - vs)});
        cf_skip_ws(obj_json, p);
        if (p < obj_json.size() && obj_json[p] == ',') { ++p; continue; }
        if (p < obj_json.size() && obj_json[p] == '}') {
            ++p; cf_skip_ws(obj_json, p);
            return p == obj_json.size();
        }
        return false;
    }
    return false;
}

static bool cf_find_top_level_key(const std::string& body, const char* target_key, size_t& out_val_pos) {
    size_t p = 0;
    cf_skip_ws(body, p);
    if (p >= body.size() || body[p] != '{') return false;
    ++p;
    while (p < body.size()) {
        cf_skip_ws(body, p);
        if (p < body.size() && body[p] == '}') return false;
        std::string key;
        if (!BpeTokenizer::parse_json_str(body, p, key)) return false;
        cf_skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') return false;
        ++p;
        cf_skip_ws(body, p);
        if (key == target_key) { out_val_pos = p; return true; }
        if (!cf_skip_json_value(body, p, 1)) return false;
        cf_skip_ws(body, p);
        if (p < body.size() && body[p] == ',') { ++p; continue; }
        break;
    }
    return false;
}

static bool parse_json_string_field(const std::string& body, const char* key, std::string& out) {
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    if (vp >= body.size() || body[vp] != '"') return false;
    return BpeTokenizer::parse_json_str(body, vp, out);
}

static bool parse_json_double_field(const std::string& body, const char* key, double& out) {
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    if (vp >= body.size() || body[vp] == 'n' || body[vp] == '"') return false;
    char* ep = nullptr;
    double v = std::strtod(body.c_str() + vp, &ep);
    if (ep == body.c_str() + vp) return false;
    out = v;
    return true;
}

static bool parse_json_int_field(const std::string& body, const char* key, int& out) {
    double v = 0.0;
    if (!parse_json_double_field(body, key, v)) return false;
    out = (int)v;
    return true;
}

static bool parse_json_bool_field(const std::string& body, const char* key, bool& out) {
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    if (body.compare(vp, 4, "true") == 0)  { out = true;  return true; }
    if (body.compare(vp, 5, "false") == 0) { out = false; return true; }
    return false;
}

static bool parse_json_raw_field(const std::string& body, const char* key, std::string& out) {
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    size_t endp = vp;
    if (!cf_skip_json_value(body, endp, 0)) return false;
    out = body.substr(vp, endp - vp);
    return true;
}

static inline bool parse_json_string_array_field(const std::string& body, const char* key,
                                          std::vector<std::string>& out, size_t max_items = 16) {
    out.clear();
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    if (vp < body.size() && body[vp] == '"') {
        std::string s;
        if (!BpeTokenizer::parse_json_str(body, vp, s)) return false;
        if (!s.empty()) out.push_back(std::move(s));
        return true;
    }
    if (vp >= body.size() || body[vp] != '[') return false;
    size_t p = vp + 1;
    while (p < body.size() && out.size() < max_items) {
        cf_skip_ws(body, p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] == '"') {
            std::string s;
            if (!BpeTokenizer::parse_json_str(body, p, s)) break;
            if (!s.empty()) out.push_back(std::move(s));
        } else {
            if (!cf_skip_json_value(body, p, 1)) break;
        }
    }
    return true;
}

static inline bool constant_time_eq(const std::string& a, const std::string& b) {
    size_t max_len = std::max(a.size(), b.size());
    unsigned char diff = (a.size() == b.size()) ? 0 : 1;
    for (size_t i = 0; i < max_len; ++i) {
        unsigned char ca = (i < a.size()) ? (unsigned char)a[i] : 0;
        unsigned char cb = (i < b.size()) ? (unsigned char)b[i] : 0;
        diff |= (unsigned char)(ca ^ cb);
    }
    return diff == 0;
}

[[maybe_unused]] static void inject_tools_system_prompt(std::vector<std::pair<std::string, std::string>>& msgs,
                                       const std::string& tools_raw,
                                       const std::string& tool_choice_raw) {
    if (tools_raw.empty() || tools_raw == "null" || tools_raw == "[]") return;
    if (tool_choice_raw == "\"none\"") return;
    std::string note = "Available tools (JSON schemas):\n" + tools_raw;
    if (!tool_choice_raw.empty() && tool_choice_raw != "null" && tool_choice_raw != "\"auto\"") {
        note += "\nTool choice preference: " + tool_choice_raw;
    }
    if (!msgs.empty() && (msgs[0].first == "system" || msgs[0].first == "developer")) {
        msgs[0].second += "\n\n" + note;
    } else {
        msgs.insert(msgs.begin(), {"system", note});
    }
}

static inline void parse_reasoning_params(const std::string& body, bool& out_think, int& out_rs,
                                          bool* out_explicit = nullptr) {
    bool has_think = false;
    bool think_val = false;
    if (parse_json_bool_field(body, "think", think_val)) {
        has_think = true;
    } else if (parse_json_bool_field(body, "enable_thinking", think_val)) {
        has_think = true;
    } else {
        // [v2.7.1] Standard OpenAI/vLLM/SGLang nested chat_template_kwargs.enable_thinking
        std::string ctk_raw;
        if (parse_json_raw_field(body, "chat_template_kwargs", ctk_raw) &&
            !ctk_raw.empty() && ctk_raw[0] == '{') {
            if (parse_json_bool_field(ctk_raw, "enable_thinking", think_val) ||
                parse_json_bool_field(ctk_raw, "think", think_val)) {
                has_think = true;
            }
        }
    }

    int rs = -1;
    bool has_rs = false;
    std::string rs_str;
    if (parse_json_string_field(body, "reasoning_strength", rs_str)) {
        std::string lo;
        lo.reserve(rs_str.size());
        for (unsigned char c : rs_str) lo.push_back((char)std::tolower(c));
        if (lo == "off" || lo == "none" || lo == "0") { rs = 0; has_rs = true; }
        else if (lo == "low" || lo == "2") { rs = 2; has_rs = true; }
        else if (lo == "med" || lo == "medium" || lo == "5") { rs = 5; has_rs = true; }
        else if (lo == "high" || lo == "8") { rs = 8; has_rs = true; }
        else if (lo == "xhigh" || lo == "max" || lo == "10") { rs = 10; has_rs = true; }
        else {
            char* ep = nullptr;
            long v = std::strtol(lo.c_str(), &ep, 10);
            if (ep != lo.c_str()) { rs = std::max(0, std::min(10, (int)v)); has_rs = true; }
        }
    } else {
        int rs_num = -1;
        if (parse_json_int_field(body, "reasoning_strength", rs_num)) {
            rs = std::max(0, std::min(10, rs_num));
            has_rs = true;
        }
    }

    // OpenAI / OMP standard "reasoning_effort" fallback when reasoning_strength is not explicitly set
    if (!has_rs) {
        std::string eff_str;
        if (parse_json_string_field(body, "reasoning_effort", eff_str)) {
            std::string lo;
            lo.reserve(eff_str.size());
            for (unsigned char c : eff_str) lo.push_back((char)std::tolower(c));
            int eff_rs = -1;
            if (lo == "none" || lo == "off") eff_rs = 0;
            else if (lo == "minimal") eff_rs = 2;
            else if (lo == "low") eff_rs = 4;
            else if (lo == "medium" || lo == "med") eff_rs = 6;
            else if (lo == "high") eff_rs = 8;
            else if (lo == "xhigh" || lo == "max") eff_rs = 10;
            if (eff_rs >= 0) {
                if (!has_think) {
                    rs = eff_rs;
                } else if (think_val && eff_rs > 0) {
                    rs = eff_rs;
                }
            }
        }
    }

    out_rs = rs;
    if (out_explicit) *out_explicit = (has_think || rs >= 0);
    if (rs == 0) {
        out_think = false;
    } else if (rs > 0) {
        out_think = has_think ? think_val : true;
    } else {
        out_think = has_think ? think_val : false;
    }
}

static inline std::vector<std::pair<std::string, std::string>> parse_messages(const std::string& body) {
    std::vector<std::pair<std::string, std::string>> msgs;
    size_t vp = 0;
    if (!cf_find_top_level_key(body, "messages", vp) || vp >= body.size() || body[vp] != '[') {
        return msgs;
    }
    size_t p = vp + 1;
    while (p < body.size()) {
        cf_skip_ws(body, p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] != '{') break;
        ++p;
        std::string role, content;
        bool has_role = false, has_content = false;
        while (p < body.size()) {
            cf_skip_ws(body, p);
            if (p < body.size() && body[p] == '}') { ++p; break; }
            std::string key;
            if (!BpeTokenizer::parse_json_str(body, p, key)) return msgs;
            cf_skip_ws(body, p);
            if (p >= body.size() || body[p] != ':') return msgs;
            ++p;
            cf_skip_ws(body, p);
            if (key == "role" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, role)) return msgs;
                has_role = true;
            } else if (key == "content" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, content)) return msgs;
                has_content = true;
            } else if (key == "content" && p < body.size() && body[p] == '[') {
                // Handle OpenAI multimodal content array by concatenating text parts
                ++p;
                std::string joined;
                while (p < body.size()) {
                    cf_skip_ws(body, p);
                    if (p < body.size() && body[p] == ']') { ++p; break; }
                    if (body[p] == ',') { ++p; continue; }
                    if (body[p] == '{') {
                        ++p;
                        std::string part_type, part_text;
                        while (p < body.size()) {
                            cf_skip_ws(body, p);
                            if (p < body.size() && body[p] == '}') { ++p; break; }
                            std::string pk;
                            if (!BpeTokenizer::parse_json_str(body, p, pk)) return msgs;
                            cf_skip_ws(body, p);
                            if (p >= body.size() || body[p] != ':') return msgs;
                            ++p;
                            cf_skip_ws(body, p);
                            if (pk == "type" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_type)) return msgs;
                            } else if (pk == "text" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_text)) return msgs;
                            } else {
                                if (!cf_skip_json_value(body, p, 2)) return msgs;
                            }
                            cf_skip_ws(body, p);
                            if (p < body.size() && body[p] == ',') ++p;
                        }
                        if (part_type == "text" && !part_text.empty()) {
                            if (!joined.empty()) joined.push_back('\n');
                            joined += part_text;
                        }
                    } else {
                        if (!cf_skip_json_value(body, p, 2)) return msgs;
                    }
                }
                content = std::move(joined);
                has_content = true;
            } else {
                if (!cf_skip_json_value(body, p, 1)) return msgs;
            }
            cf_skip_ws(body, p);
            if (p < body.size() && body[p] == ',') ++p;
        }
        if (has_role && has_content) {
            msgs.push_back({std::move(role), std::move(content)});
        }
    }
    return msgs;
}

static bool is_muse_template(const BpeTokenizer& tok) {
    return tok.token_to_id("<|start|>") >= 0 && tok.token_to_id("<|message|>") >= 0 && tok.token_to_id("<|eot|>") >= 0;
}

static bool is_nemotron_cascade_template(const BpeTokenizer& tok, const ModelConfig& C) {
    if (C.model_type == "nemotron_h_moe" || C.model_type == "nemotron_h") return true;
    if (tok.token_to_id("<|im_start|>") >= 0 && tok.token_to_id("<|im_end|>") >= 0 &&
        tok.token_to_id("<think>") >= 0 && tok.token_to_id("</think>") >= 0 &&
        (tok.is_tekken_family() || (tok.token_to_id("<s>") == 1 && tok.token_to_id("[INST]") >= 0))) {
        return true;
    }
    return false;
}

static std::string cf_trim_ws_inline(const std::string& x) {
    size_t a = 0, b = x.size();
    while (a < b && (x[a] == ' ' || x[a] == '\n' || x[a] == '\r' || x[a] == '\t')) ++a;
    while (b > a && (x[b - 1] == ' ' || x[b - 1] == '\n' || x[b - 1] == '\r' || x[b - 1] == '\t')) --b;
    return x.substr(a, b - a);
}

static std::string format_chat_msgs(const BpeTokenizer& tok, const ModelConfig& C,
                                    const std::vector<std::pair<std::string, std::string>>& msgs,
                                    bool enable_think = false, int reasoning_strength = -1) {
    if (C.model_type == "dory2" || C.is_dory2) {
        std::string sys_msg;
        size_t start_m = 0;
        if (!msgs.empty() && (msgs[0].first == "system" || msgs[0].first == "developer")) {
            sys_msg = msgs[0].second;
            start_m = 1;
        }
        std::string s = "<|im_start|>system\n" + sys_msg + "<|im_end|>\n";
        for (size_t i = start_m; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.first == "assistant") {
                std::string content = m.second;
                if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                    content = "<think></think>" + content;
                }
                s += "<|im_start|>assistant\n" + cf_trim_ws_inline(content) + "<|im_end|>\n";
            } else {
                std::string role = (m.first == "developer") ? "system" : (m.first == "tool" ? "user" : m.first);
                s += "<|im_start|>" + role + "\n" + m.second + "<|im_end|>\n";
            }
        }
        bool eff_think = (reasoning_strength == 0) ? false : enable_think;
        s += eff_think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>";
        return s;
    }
    if (is_nemotron_cascade_template(tok, C)) {
        std::string s = (tok.token_to_id("<s>") >= 0) ? "<s>" : "";
        std::string sys_msg;
        size_t start_m = 0;
        if (!msgs.empty() && (msgs[0].first == "system" || msgs[0].first == "developer")) {
            sys_msg = msgs[0].second;
            start_m = 1;
        }
        // Nemotron-Cascade-3 chat_template.jinja ALWAYS emits the leading system block (even when empty)
        s += "<|im_start|>system\n" + sys_msg + "<|im_end|>\n";
        for (size_t i = start_m; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.first == "assistant") {
                std::string content = m.second;
                if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                    content = "<think></think>" + content;
                }
                s += "<|im_start|>assistant\n" + cf_trim_ws_inline(content) + "<|im_end|>\n";
            } else {
                std::string role = (m.first == "developer") ? "system" : m.first;
                s += "<|im_start|>" + role + "\n" + m.second + "<|im_end|>\n";
            }
        }
        bool eff_think = (reasoning_strength == 0) ? false : enable_think;
        s += eff_think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
        return s;
    }
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        std::string s;
        for (const auto& m : msgs) {
            s += "<|im_start|>" + m.first + "\n";
            if (is_q3_think && m.first == "assistant" && m.second.find("<think>") == std::string::npos && m.second.find("</think>") == std::string::npos) {
                s += "<think>\n\n</think>\n\n";
            }
            s += m.second + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) {
            s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return s;
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        std::string s = "[gMASK]<sop>";
        for (const auto& m : msgs) {
            s += "<|" + m.first + "|>\n" + m.second;
        }
        s += "<|assistant|>\n";
        if (C.supports_thinking && !enable_think && tok.token_to_id("<think>") >= 0) {
            s += "<think></think>";
        }
        return s;
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        std::string s = "<bos>";
        for (const auto& m : msgs) {
            std::string role = (m.first == "assistant") ? "model" : m.first;
            s += "<|turn>" + role + "\n" + m.second + "<turn|>\n";
        }
        s += "<|turn>model\n";
        s += enable_think ? "<|channel>thought\n" : "<|channel>thought\n<channel|>";
        return s;
    }
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s = (tok.token_to_id("<s>") >= 0) ? "<s>" : "";
        std::string sys_txt;
        for (const auto& m : msgs) {
            if (m.first == "system") { sys_txt = m.second; continue; }
            if (m.first == "user") {
                s += "[INST] ";
                if (!sys_txt.empty()) { s += sys_txt + "\n\n"; sys_txt.clear(); }
                s += m.second + " [/INST]";
            } else if (m.first == "assistant") {
                s += m.second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
            }
        }
        return s;
    }
    if (is_muse_template(tok)) {
        std::string s = (tok.token_to_id("<|begin_of_text|>") >= 0) ? "<|begin_of_text|>" : "";
        std::string sys_extra;
        size_t start_m = 0;
        if (!msgs.empty() && (msgs[0].first == "system" || msgs[0].first == "developer")) {
            sys_extra = msgs[0].second;
            start_m = 1;
        }
        std::string sys_body = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                               "Knowledge cutoff: 2026-02-28.";
        if (!sys_extra.empty()) sys_body += "\n\n" + sys_extra;
        std::string sys_low = sys_extra;
        for (char& ch : sys_low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        if (sys_low.find("reasoning strength:") == std::string::npos) {
            int rs = (reasoning_strength >= 0 && reasoning_strength <= 10) ? reasoning_strength : 8;
            sys_body += "\n\nReasoning strength: " + std::to_string(rs) + ".";
        }
        if (sys_low.find("# valid recipients:") == std::string::npos) {
            sys_body += "\n\nUse the appropriate recipient for each message:\n\n"
                        "- \"self\": private reasoning and tool planning.\n"
                        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
                        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                        "# Valid recipients: \"self\", \"commentary\", \"user\".";
        }
        s += "<|start|>system<|message|>" + sys_body + "<|eot|>";
        for (size_t i = start_m; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.first == "assistant") {
                s += "<|start|>assistant to=user<|message|>" + m.second + "<|eot|>";
            } else {
                s += "<|start|>" + m.first + "<|message|>" + m.second + "<|eot|>";
            }
        }
        bool eff_think = (reasoning_strength == 0) ? false : enable_think;
        s += eff_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>";
        return s;
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0) {
        std::string s = "<|begin_of_text|>";
        for (const auto& m : msgs) {
            s += "<|start_header_id|>" + m.first + "<|end_header_id|>\n\n" + m.second + "<|eot_id|>";
        }
        s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return s;
    }
    std::string s;
    for (const auto& m : msgs) s += m.first + ": " + m.second + "\n";
    return s + "assistant:";
}

static inline std::string format_chat_suffix(const BpeTokenizer& tok, const ModelConfig& C,
                                      const std::vector<std::pair<std::string, std::string>>& msgs,
                                      size_t start_idx, bool enable_think = false, int reasoning_strength = -1) {
    if (is_nemotron_cascade_template(tok, C)) {
        std::string s = "<|im_end|>\n";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.first == "assistant") {
                std::string content = m.second;
                if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                    content = "<think></think>" + content;
                }
                s += "<|im_start|>assistant\n" + cf_trim_ws_inline(content) + "<|im_end|>\n";
            } else {
                std::string role = (m.first == "developer") ? "system" : m.first;
                s += "<|im_start|>" + role + "\n" + m.second + "<|im_end|>\n";
            }
        }
        bool eff_think = (reasoning_strength == 0) ? false : enable_think;
        s += eff_think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
        return s;
    }
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        std::string s = "<|im_end|>\n";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            s += "<|im_start|>" + m.first + "\n";
            if (is_q3_think && m.first == "assistant" && m.second.find("<think>") == std::string::npos && m.second.find("</think>") == std::string::npos) {
                s += "<think>\n\n</think>\n\n";
            }
            s += m.second + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        return s;
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        std::string s;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            s += "<|" + msgs[i].first + "|>\n" + msgs[i].second;
        }
        s += "<|assistant|>\n";
        if (C.supports_thinking && !enable_think && tok.token_to_id("<think>") >= 0) {
            s += "<think></think>";
        }
        return s;
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        std::string s = "<turn|>\n";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            std::string role = (msgs[i].first == "assistant") ? "model" : msgs[i].first;
            s += "<|turn>" + role + "\n" + msgs[i].second + "<turn|>\n";
        }
        s += "<|turn>model\n";
        s += enable_think ? "<|channel>thought\n" : "<|channel>thought\n<channel|>";
        return s;
    }
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s = (tok.token_to_id("</s>") >= 0) ? "</s>" : "";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            if (msgs[i].first == "user") s += "[INST] " + msgs[i].second + " [/INST]";
            else if (msgs[i].first == "assistant") s += msgs[i].second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
        }
        return s;
    }
    if (is_muse_template(tok)) {
        std::string s = "<|eot|>";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            if (msgs[i].first == "assistant")
                s += "<|start|>assistant to=user<|message|>" + msgs[i].second + "<|eot|>";
            else
                s += "<|start|>" + msgs[i].first + "<|message|>" + msgs[i].second + "<|eot|>";
        }
        bool eff_think = (reasoning_strength == 0) ? false : enable_think;
        return s + (eff_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>");
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0) {
        std::string s = "<|eot_id|>";
        for (size_t i = start_idx; i < msgs.size(); ++i)
            s += "<|start_header_id|>" + msgs[i].first + "<|end_header_id|>\n\n" + msgs[i].second + "<|eot_id|>";
        return s + "<|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    std::string s = "\n";
    for (size_t i = start_idx; i < msgs.size(); ++i) s += msgs[i].first + ": " + msgs[i].second + "\n";
    return s + "assistant:";
}

static std::string trim_ws(const std::string& x) {
    size_t a = 0, b = x.size();
    while (a < b && (x[a] == ' ' || x[a] == '\n' || x[a] == '\r' || x[a] == '\t')) ++a;
    while (b > a && (x[b-1] == ' ' || x[b-1] == '\n' || x[b-1] == '\r' || x[b-1] == '\t')) --b;
    return x.substr(a, b - a);
}

static inline std::string strip_think_block(const std::string& x) {
    std::string cur = x;
    // Muse-Glimmer user transition or Pliny/LoRA bare assistant transition (take whichever occurs last)
    size_t best_end = std::string::npos;
    for (const char* marker : {"<|start|>assistant to=user<|message|>", "<|start|>assistant<|message|>"}) {
        size_t p = cur.rfind(marker);
        if (p != std::string::npos) {
            size_t endp = p + std::strlen(marker);
            if (best_end == std::string::npos || endp > best_end) best_end = endp;
        }
    }
    if (best_end != std::string::npos) cur = cur.substr(best_end);
    size_t p_q = cur.rfind("</think>");
    if (p_q != std::string::npos) return trim_ws(cur.substr(p_q + 8));
    size_t p_g = cur.rfind("<channel|>");
    if (p_g != std::string::npos) return trim_ws(cur.substr(p_g + 10));
    return trim_ws(cur);
}

static std::string strip_trailing_ctl_tags(std::string s) {
    static const char* const TAGS[] = {"<|eot|>", "<|eom|>", "<|end_of_text|>", "<|im_end|>", "<turn|>"};
    bool changed = true;
    while (changed) {
        changed = false;
        while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) {
            s.pop_back();
            changed = true;
        }
        for (const char* t : TAGS) {
            size_t tl = std::strlen(t);
            if (s.size() >= tl && s.compare(s.size() - tl, tl, t) == 0) {
                s.resize(s.size() - tl);
                changed = true;
                break;
            }
        }
    }
    return s;
}

struct SplitReasoning {
    std::string reasoning;
    std::string content;
};

struct ReasoningStreamSplitter {
    bool in_reasoning = false;
    bool saw_transition = false;
    bool leading_ws_trimmed = false;
    std::string pending;

    explicit ReasoningStreamSplitter(bool think_started = false) : in_reasoning(think_started) {}

    // Returns {match_pos, match_len, next_in_reasoning} or match_pos == npos.
    static bool find_next_marker(const std::string& s, bool allow_bare_close,
                                 size_t& out_pos, size_t& out_len, bool& out_next_reason) {
        size_t best_pos = std::string::npos, best_len = 0;
        bool best_reason = false;
        auto consider = [&](size_t p, size_t l, bool r) {
            if (p != std::string::npos && p < best_pos) { best_pos = p; best_len = l; best_reason = r; }
        };

        // Qwen / Gemma 4 tags
        consider(s.find("<think>"), 7, true);
        consider(s.find("<|channel>thought"), 17, true);
        if (allow_bare_close) {
            consider(s.find("</think>"), 8, false);
            consider(s.find("<channel|>"), 10, false);
        }

        // Muse / Pliny: (?:<|eom|>\s*)?<|start|>\s*assistant(?:\s+to=([a-zA-Z0-9_-]+))?\s*<|message|>
        size_t search_from = 0;
        while (search_from < s.size()) {
            size_t st = s.find("<|start|>", search_from);
            if (st == std::string::npos) break;
            size_t mstart = st;
            // Include preceding "<|eom|>" + optional whitespace if present
            size_t b = st;
            while (b > 0 && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
            if (b >= 7 && s.compare(b - 7, 7, "<|eom|>") == 0) mstart = b - 7;

            size_t p = st + 9;
            while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
            if (s.compare(p, 9, "assistant") != 0) { search_from = st + 9; continue; }
            p += 9;
            while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
            std::string to = "user";
            if (s.compare(p, 3, "to=") == 0) {
                p += 3;
                size_t ts = p;
                while (p < s.size() && (std::isalnum((unsigned char)s[p]) || s[p] == '_' || s[p] == '-')) ++p;
                if (p > ts) {
                    to = s.substr(ts, p - ts);
                    for (char& c : to) c = (char)std::tolower((unsigned char)c);
                }
                while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
            }
            if (s.compare(p, 11, "<|message|>") == 0) {
                size_t mlen = (p + 11) - mstart;
                bool next_r = (to == "self");
                consider(mstart, mlen, next_r);
                break;
            }
            search_from = st + 9;
        }

        if (best_pos == std::string::npos) return false;
        out_pos = best_pos; out_len = best_len; out_next_reason = best_reason;
        return true;
    }

    static size_t partial_marker_tail_len(const std::string& s) {
        size_t hold = 0;
        size_t lt = s.rfind('<');
        if (lt != std::string::npos) {
            size_t tail_len = s.size() - lt;
            if (tail_len <= 64) {
                std::string tail = s.substr(lt);
                static const char* const PREFIXES[] = {
                    "<think>", "</think>", "<|channel>thought", "<channel|>",
                    "<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|end_of_text|>", "<|im_end|>", "<turn|>"
                };
                for (const char* pfx : PREFIXES) {
                    size_t pl = std::strlen(pfx);
                    size_t cmp = std::min(tail.size(), pl);
                    if (tail.compare(0, cmp, pfx, cmp) == 0) { hold = std::max(hold, tail_len); break; }
                }
                if (tail.rfind("<|eom|>", 0) == 0 || tail.rfind("<|start|>", 0) == 0) {
                    hold = std::max(hold, tail_len);
                }
            }
        }
        // Always hold back from an incomplete <|eom|>... or <|start|>... sequence (never flush prefix early!)
        size_t eom_lt = s.rfind("<|eom|>");
        if (eom_lt != std::string::npos && s.size() - eom_lt <= 72) hold = std::max(hold, s.size() - eom_lt);
        size_t st_lt = s.rfind("<|start|>");
        if (st_lt != std::string::npos && s.size() - st_lt <= 64) hold = std::max(hold, s.size() - st_lt);
        return hold;
    }

    void emit_slice(const std::string& slice, bool to_reason, SplitReasoning& out) {
        if (slice.empty()) return;
        if (to_reason) {
            out.reasoning += slice;
        } else {
            if (!leading_ws_trimmed) {
                size_t k = 0;
                while (k < slice.size() && (slice[k] == ' ' || slice[k] == '\n' || slice[k] == '\r' || slice[k] == '\t')) ++k;
                if (k < slice.size()) {
                    leading_ws_trimmed = true;
                    out.content.append(slice, k, slice.size() - k);
                }
            } else {
                out.content += slice;
            }
        }
    }

    SplitReasoning push(const std::string& chunk) {
        SplitReasoning out;
        pending += chunk;
        while (!pending.empty()) {
            size_t pos = 0, len = 0;
            bool next_r = false;
            bool allow_close = in_reasoning;
            if (!find_next_marker(pending, allow_close, pos, len, next_r)) {
                size_t hold = partial_marker_tail_len(pending);
                if (pending.size() > hold) {
                    emit_slice(pending.substr(0, pending.size() - hold), in_reasoning, out);
                    pending.erase(0, pending.size() - hold);
                }
                break;
            }
            emit_slice(pending.substr(0, pos), in_reasoning, out);
            pending.erase(0, pos + len);
            in_reasoning = next_r;
            saw_transition = true;
            if (!in_reasoning) leading_ws_trimmed = false;
        }
        return out;
    }

    SplitReasoning finish() {
        SplitReasoning out;
        if (!pending.empty()) {
            std::string tail = strip_trailing_ctl_tags(std::move(pending));
            pending.clear();
            emit_slice(tail, in_reasoning, out);
        }
        out.reasoning = trim_ws(out.reasoning);
        out.content = strip_trailing_ctl_tags(std::move(out.content));
        return out;
    }
};

static SplitReasoning split_reasoning_text(const std::string& raw, bool think_started = false) {
    bool eff_start = think_started;
    if (!eff_start) {
        // Infer start-in-reasoning if output opens with a Muse/Pliny user transition or bare closing tag
        size_t pos = 0, len = 0; bool nr = false;
        if (ReasoningStreamSplitter::find_next_marker(raw, true, pos, len, nr)) {
            std::string tag = raw.substr(pos, len);
            if (tag == "</think>" || tag == "<channel|>" ||
                (!nr && tag.find("<|start|>") != std::string::npos && pos > 0)) {
                eff_start = true;
            }
        }
    }
    ReasoningStreamSplitter sp(eff_start);
    SplitReasoning a = sp.push(raw);
    SplitReasoning b = sp.finish();
    SplitReasoning out;
    out.reasoning = trim_ws(a.reasoning + b.reasoning);
    out.content = strip_trailing_ctl_tags(a.content + b.content);
    return out;
}

struct StopSeqFilter {
    std::vector<std::string> stops;
    size_t max_len = 0;
    std::string pending;
    bool hit = false;

    explicit StopSeqFilter(std::vector<std::string> s) : stops(std::move(s)) {
        for (const auto& x : stops) if (x.size() > max_len) max_len = x.size();
    }

    std::string push(const std::string& chunk) {
        if (stops.empty()) return chunk;
        if (hit) return "";
        pending += chunk;
        size_t best_pos = std::string::npos;
        for (const auto& st : stops) {
            if (st.empty()) continue;
            size_t p = pending.find(st);
            if (p != std::string::npos && p < best_pos) best_pos = p;
        }
        if (best_pos != std::string::npos) {
            hit = true;
            std::string emit = pending.substr(0, best_pos);
            pending.clear();
            return emit;
        }
        size_t hold = (max_len > 1) ? (max_len - 1) : 0;
        if (pending.size() <= hold) return "";
        std::string emit = pending.substr(0, pending.size() - hold);
        pending.erase(0, pending.size() - hold);
        return emit;
    }

    std::string finish() {
        if (hit) return "";
        std::string out = std::move(pending);
        pending.clear();
        return out;
    }
};

static inline std::string format_chat(const BpeTokenizer& tok, const ModelConfig& C, const std::string& user_msg) {
    return format_chat_msgs(tok, C, {{"user", user_msg}}, false);
}

static inline void register_eos_tokens(const BpeTokenizer& tok, ModelConfig& cfg) {
    for (const char* eos_tok : {"<turn|>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<|eot|>", "<|end_of_text|>"}) {
        if (int eid = tok.token_to_id(eos_tok); eid >= 0) {
            if (!is_eos(cfg, eid)) cfg.eos_token_ids.push_back(eid);
        }
    }
}

template <typename EngineT>
static void pin_core_tokens(const BpeTokenizer& tok, EngineT& eng) {
    eng.lm_pinned_ids.clear();
    std::vector<uint8_t> seen((size_t)std::max(1, eng.model.cfg.vocab_size), 0);
    auto add_pin = [&](int id) {
        if (id >= 0 && id < eng.model.cfg.vocab_size && !seen[id]) { seen[id] = 1; eng.lm_pinned_ids.push_back(id); }
    };
    auto pin_str = [&](const std::string& s) {
        auto ids = tok.encode(s);
        for (int id : ids) add_pin(id);
        add_pin(tok.token_to_id(s));
    };
    for (int c = 32; c < 127; ++c) {
        std::string s(1, (char)c);
        pin_str(s);
        if (c != 32) pin_str(std::string(" ") + s);
    }
    for (const char* ws : {"\n", "\n\n", "\t", "\r\n", "  ", "    ", "        ", "()", "{}", "[]", "=>", "==", "===", "!==", "&&", "||", "->"}) {
        pin_str(ws);
    }
    // Always pin chat/reasoning/tool control tokens so Stage-1 sparse LM head NEVER misses turn/thought/tool transitions!
    for (const char* ctl : {"<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|end_of_text|>",
                            "</think>", "<think>", "<channel|>", "<|channel>",
                            "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                            "<|im_start|>", "<|im_end|>"}) {
        add_pin(tok.token_to_id(ctl));
    }
    for (const char* xml_tc : {"<function=", "</function>", "<parameter=", "</parameter>"}) {
        pin_str(xml_tc);
    }
}

// =============================================================================
// [v2.2-agent-tools] Native OpenAI Tools / Tool-Choice / Multi-Family Wire Codec
// Supports Muse-Glimmer-1.5 (Harmony/Atem) + Qwen3/Qwen4 (Hermes JSON & Qwen4 XML)
// =============================================================================

struct ToolCall {
    std::string id;        // unique "call_..." identifier
    std::string name;      // function name
    std::string arguments; // canonical JSON object string
};

struct ToolParamSchema {
    std::string name;
    std::string type; // "string", "integer", "number", "boolean", "array", "object", "null", or ""
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters_raw; // raw JSON object for parameters schema
    std::string raw_json;       // canonical {"type":"function","function":{...}} JSON
    std::vector<ToolParamSchema> prop_types;
    bool has_description = false;
    std::string fn_raw;         // raw function JSON object (preserves extra keys for Nemotron XML template)
};

enum class ToolChoiceMode {
    Auto,
    None,
    Required,
    Specific
};

struct ToolChoiceSpec {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string function_name;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string name;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
};

struct ParsedAssistantOutput {
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
    bool has_tool_calls() const { return !tool_calls.empty(); }
};

static std::string cf_next_tool_call_id() {
    static std::atomic<uint64_t> g_call_seq{1};
    uint64_t seq = g_call_seq.fetch_add(1, std::memory_order_relaxed);
    // Mix sequence with a lightweight hash so IDs are compact, deterministic-format, and unique
    uint64_t h = (seq * 0x9E3779B97F4A7C15ULL) ^ (seq >> 17);
    char buf[40];
    std::snprintf(buf, sizeof(buf), "call_%04llu_%08x",
                  (unsigned long long)seq, (unsigned int)(h & 0xFFFFFFFFu));
    return buf;
}

static std::string cf_to_lower_ascii(const std::string& s) {
    std::string o = s;
    for (char& c : o) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return o;
}

static std::string cf_replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

static std::string cf_unescape_html_attr(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '&') {
            if (s.compare(i, 6, "&quot;") == 0)      { o.push_back('"');  i += 6; continue; }
            else if (s.compare(i, 5, "&#39;") == 0)  { o.push_back('\''); i += 5; continue; }
            else if (s.compare(i, 6, "&apos;") == 0) { o.push_back('\''); i += 6; continue; }
            else if (s.compare(i, 4, "&lt;") == 0)   { o.push_back('<');  i += 4; continue; }
            else if (s.compare(i, 4, "&gt;") == 0)   { o.push_back('>');  i += 4; continue; }
            else if (s.compare(i, 5, "&amp;") == 0)  { o.push_back('&');  i += 5; continue; }
        }
        o.push_back(s[i++]);
    }
    return o;
}

static std::string cf_muse_esc(const std::string& s) {
    std::string o = cf_replace_all(s, "<|", "< |");
    o = cf_replace_all(std::move(o), "< |oro_img_marker|>", "<|oro_img_marker|>"); // keep the internal image slot
    o = cf_replace_all(std::move(o), "<image>", "< image>");
    o = cf_replace_all(std::move(o), "<video>", "< video>");
    return o;
}

static std::string cf_muse_esc_header(const std::string& s) {
    std::string o = cf_muse_esc(s);
    for (char& c : o) if (c == '\r' || c == '\n') c = ' ';
    return o;
}

static std::string cf_muse_esc_attr(const std::string& s) {
    std::string o = cf_muse_esc_header(s);
    o = cf_replace_all(std::move(o), "&", "&amp;");
    o = cf_replace_all(std::move(o), "\"", "&quot;");
    o = cf_replace_all(std::move(o), "'", "&#39;");
    o = cf_replace_all(std::move(o), "<", "&lt;");
    o = cf_replace_all(std::move(o), ">", "&gt;");
    return o;
}

static std::string cf_json_raw_to_xml_text(const std::string& raw_val) {
    size_t p = 0;
    cf_skip_ws(raw_val, p);
    if (p < raw_val.size() && raw_val[p] == '"') {
        std::string s;
        if (BpeTokenizer::parse_json_str(raw_val, p, s)) return s;
    }
    return trim_ws(raw_val);
}

static std::string cf_find_tool_param_type(const std::vector<ToolDef>& tools,
                                           const std::string& fn_name,
                                           const std::string& param_name) {
    for (const auto& t : tools) {
        if (t.name != fn_name) continue;
        for (const auto& p : t.prop_types) {
            if (p.name == param_name) return p.type;
        }
    }
    return "";
}

static std::string cf_xml_val_to_json_value(const std::string& val, const std::string& schema_type) {
    std::string trimmed = trim_ws(val);
    std::string st_low = cf_to_lower_ascii(schema_type);
    if (st_low == "string") {
        return "\"" + json_escape(val) + "\"";
    }
    if (st_low == "boolean") {
        std::string tl = cf_to_lower_ascii(trimmed);
        if (tl == "true")  return "true";
        if (tl == "false") return "false";
        return "\"" + json_escape(val) + "\"";
    }
    if (st_low == "integer" || st_low == "number") {
        if (cf_is_strict_json_number(trimmed)) return trimmed;
        return "\"" + json_escape(val) + "\"";
    }
    if (st_low == "null") {
        if (cf_to_lower_ascii(trimmed) == "null") return "null";
        return "\"" + json_escape(val) + "\"";
    }
    if (st_low == "array" || st_low == "object") {
        if (!trimmed.empty() && ((st_low == "array" && trimmed[0] == '[') || (st_low == "object" && trimmed[0] == '{')) &&
            cf_is_valid_json_value(trimmed)) {
            return trimmed;
        }
        return "\"" + json_escape(val) + "\"";
    }
    // Untyped / schema-free inference (strict RFC 8259 to avoid corrupting strings like "04" or "9.6p1")
    if (trimmed == "true" || trimmed == "false" || trimmed == "null") return trimmed;
    if (!trimmed.empty() && (trimmed[0] == '{' || trimmed[0] == '[') && cf_is_valid_json_value(trimmed)) {
        return trimmed;
    }
    if (cf_is_strict_json_number(trimmed)) return trimmed;
    return "\"" + json_escape(val) + "\"";
}

static std::vector<ToolDef> parse_tools_array(const std::string& tools_raw) {
    std::vector<ToolDef> out;
    size_t p = 0;
    cf_skip_ws(tools_raw, p);
    if (p >= tools_raw.size() || tools_raw[p] != '[') return out;
    ++p;
    while (p < tools_raw.size()) {
        cf_skip_ws(tools_raw, p);
        if (p >= tools_raw.size() || tools_raw[p] == ']') break;
        if (tools_raw[p] == ',') { ++p; continue; }
        size_t es = p;
        if (!cf_skip_json_value(tools_raw, p, 1)) break;
        std::string elem = tools_raw.substr(es, p - es);
        if (elem.empty() || elem[0] != '{') continue;

        std::string fn_obj = elem;
        std::string nested_fn;
        if (parse_json_raw_field(elem, "function", nested_fn) && !nested_fn.empty() && nested_fn[0] == '{') {
            fn_obj = std::move(nested_fn);
        }
        ToolDef td;
        if (!parse_json_string_field(fn_obj, "name", td.name) || td.name.empty()) continue;
        td.has_description = parse_json_string_field(fn_obj, "description", td.description);
        td.fn_raw = fn_obj;
        if (!parse_json_raw_field(fn_obj, "parameters", td.parameters_raw) || td.parameters_raw.empty() || td.parameters_raw[0] != '{') {
            td.parameters_raw = "{\"type\":\"object\",\"properties\":{}}";
        }
        // Extract top-level properties.<k>.type for schema-aware XML/Atem coercion
        std::string props_raw;
        if (parse_json_raw_field(td.parameters_raw, "properties", props_raw) && !props_raw.empty() && props_raw[0] == '{') {
            std::vector<std::pair<std::string, std::string>> prop_kvs;
            if (cf_parse_json_object_kv(props_raw, prop_kvs)) {
                for (const auto& kv : prop_kvs) {
                    std::string ptype;
                    if (!kv.second.empty() && kv.second[0] == '{') {
                        parse_json_string_field(kv.second, "type", ptype);
                    }
                    td.prop_types.push_back({kv.first, std::move(ptype)});
                }
            }
        }
        td.raw_json = "{\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(td.name) +
                      "\",\"description\":\"" + json_escape(td.description) +
                      "\",\"parameters\":" + td.parameters_raw + "}}";
        out.push_back(std::move(td));
    }
    return out;
}

static ToolChoiceSpec parse_tool_choice(const std::string& tool_choice_raw) {
    ToolChoiceSpec tc;
    size_t p = 0;
    cf_skip_ws(tool_choice_raw, p);
    if (p >= tool_choice_raw.size()) return tc;
    if (tool_choice_raw[p] == '"') {
        std::string s;
        if (BpeTokenizer::parse_json_str(tool_choice_raw, p, s)) {
            std::string lo = cf_to_lower_ascii(s);
            if (lo == "none") tc.mode = ToolChoiceMode::None;
            else if (lo == "required" || lo == "any") tc.mode = ToolChoiceMode::Required;
            else tc.mode = ToolChoiceMode::Auto;
        }
        return tc;
    }
    if (tool_choice_raw[p] == '{') {
        std::string fn_raw, fn_name;
        if (parse_json_raw_field(tool_choice_raw, "function", fn_raw) && !fn_raw.empty() && fn_raw[0] == '{') {
            parse_json_string_field(fn_raw, "name", fn_name);
        } else {
            parse_json_string_field(tool_choice_raw, "name", fn_name);
        }
        if (!fn_name.empty()) {
            tc.mode = ToolChoiceMode::Specific;
            tc.function_name = std::move(fn_name);
        }
    }
    return tc;
}

static std::vector<ToolCall> parse_message_tool_calls_array(const std::string& arr_raw) {
    std::vector<ToolCall> out;
    size_t p = 0;
    cf_skip_ws(arr_raw, p);
    if (p >= arr_raw.size() || arr_raw[p] != '[') return out;
    ++p;
    while (p < arr_raw.size()) {
        cf_skip_ws(arr_raw, p);
        if (p >= arr_raw.size() || arr_raw[p] == ']') break;
        if (arr_raw[p] == ',') { ++p; continue; }
        size_t es = p;
        if (!cf_skip_json_value(arr_raw, p, 1)) break;
        std::string elem = arr_raw.substr(es, p - es);
        if (elem.empty() || elem[0] != '{') continue;

        ToolCall tc;
        parse_json_string_field(elem, "id", tc.id);
        std::string fn_obj = elem;
        std::string nested_fn;
        if (parse_json_raw_field(elem, "function", nested_fn) && !nested_fn.empty() && nested_fn[0] == '{') {
            fn_obj = std::move(nested_fn);
        }
        if (!parse_json_string_field(fn_obj, "name", tc.name) || tc.name.empty()) continue;

        std::string args_raw;
        if (parse_json_raw_field(fn_obj, "arguments", args_raw) && !args_raw.empty()) {
            size_t ap = 0;
            cf_skip_ws(args_raw, ap);
            if (ap < args_raw.size() && args_raw[ap] == '"') {
                std::string unesc;
                if (BpeTokenizer::parse_json_str(args_raw, ap, unesc)) {
                    tc.arguments = unesc.empty() ? "{}" : std::move(unesc);
                } else {
                    tc.arguments = "{}";
                }
            } else if (ap < args_raw.size() && args_raw[ap] == '{') {
                tc.arguments = args_raw.substr(ap);
            } else {
                tc.arguments = "{}";
            }
        } else {
            tc.arguments = "{}";
        }
        if (tc.id.empty()) tc.id = cf_next_tool_call_id();
        out.push_back(std::move(tc));
    }
    return out;
}

// Structured OpenAI message parser supporting text, multimodal image_url, content:null,
// assistant tool_calls / reasoning_content, and role:"tool" (tool_call_id / name).
static std::vector<ChatMessage> parse_chat_messages(const std::string& body,
                                                    std::vector<std::string>* out_image_uris = nullptr) {
    if (out_image_uris) out_image_uris->clear();
    std::vector<ChatMessage> msgs;
    size_t vp = 0;
    if (!cf_find_top_level_key(body, "messages", vp) || vp >= body.size() || body[vp] != '[') {
        return msgs;
    }
    static constexpr const char* kImgMarker = "<|oro_img_marker|>";
    size_t p = vp + 1;
    while (p < body.size()) {
        cf_skip_ws(body, p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] != '{') break;
        ++p;
        ChatMessage m;
        bool has_role = false, has_content = false;
        while (p < body.size()) {
            cf_skip_ws(body, p);
            if (p < body.size() && body[p] == '}') { ++p; break; }
            std::string key;
            if (!BpeTokenizer::parse_json_str(body, p, key)) return msgs;
            cf_skip_ws(body, p);
            if (p >= body.size() || body[p] != ':') return msgs;
            ++p;
            cf_skip_ws(body, p);
            if (key == "role" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, m.role)) return msgs;
                has_role = true;
            } else if (key == "content" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, m.content)) return msgs;
                has_content = true;
            } else if (key == "content" && body.compare(p, 4, "null") == 0) {
                p += 4;
                m.content.clear();
                has_content = true;
            } else if (key == "content" && p < body.size() && body[p] == '[') {
                ++p;
                std::string joined;
                while (p < body.size()) {
                    cf_skip_ws(body, p);
                    if (p < body.size() && body[p] == ']') { ++p; break; }
                    if (body[p] == ',') { ++p; continue; }
                    if (body[p] == '{') {
                        ++p;
                        std::string part_type, part_text, part_img_url;
                        while (p < body.size()) {
                            cf_skip_ws(body, p);
                            if (p < body.size() && body[p] == '}') { ++p; break; }
                            std::string pk;
                            if (!BpeTokenizer::parse_json_str(body, p, pk)) return msgs;
                            cf_skip_ws(body, p);
                            if (p >= body.size() || body[p] != ':') return msgs;
                            ++p;
                            cf_skip_ws(body, p);
                            if (pk == "type" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_type)) return msgs;
                            } else if (pk == "text" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_text)) return msgs;
                            } else if (pk == "image_url" && p < body.size() && body[p] == '{') {
                                ++p;
                                while (p < body.size()) {
                                    cf_skip_ws(body, p);
                                    if (p < body.size() && body[p] == '}') { ++p; break; }
                                    std::string uk;
                                    if (!BpeTokenizer::parse_json_str(body, p, uk)) return msgs;
                                    cf_skip_ws(body, p);
                                    if (p >= body.size() || body[p] != ':') return msgs;
                                    ++p;
                                    cf_skip_ws(body, p);
                                    if (uk == "url" && p < body.size() && body[p] == '"') {
                                        if (!BpeTokenizer::parse_json_str(body, p, part_img_url)) return msgs;
                                    } else {
                                        if (!cf_skip_json_value(body, p, 3)) return msgs;
                                    }
                                    cf_skip_ws(body, p);
                                    if (p < body.size() && body[p] == ',') ++p;
                                }
                            } else if (pk == "image_url" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_img_url)) return msgs;
                            } else {
                                if (!cf_skip_json_value(body, p, 2)) return msgs;
                            }
                            cf_skip_ws(body, p);
                            if (p < body.size() && body[p] == ',') ++p;
                        }
                        if ((part_type == "text" || part_type == "input_text" || part_type == "output_text") && !part_text.empty()) {
                            if (!joined.empty()) joined.push_back('\n');
                            joined += part_text;
                        } else if (out_image_uris && (part_type == "image_url" || part_type == "input_image") && !part_img_url.empty()) {
                            if (out_image_uris->size() < 8) {
                                out_image_uris->push_back(std::move(part_img_url));
                                joined += kImgMarker;
                            }
                        }
                    } else {
                        if (!cf_skip_json_value(body, p, 2)) return msgs;
                    }
                }
                m.content = std::move(joined);
                has_content = true;
            } else if ((key == "reasoning_content" || key == "reasoning") && p < body.size() && body[p] == '"') {
                std::string r;
                if (!BpeTokenizer::parse_json_str(body, p, r)) return msgs;
                if (m.reasoning_content.empty()) m.reasoning_content = std::move(r);
            } else if (key == "name" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, m.name)) return msgs;
            } else if (key == "tool_call_id" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, m.tool_call_id)) return msgs;
            } else if (key == "tool_calls" && p < body.size() && body[p] == '[') {
                size_t ts = p;
                if (!cf_skip_json_value(body, p, 1)) return msgs;
                m.tool_calls = parse_message_tool_calls_array(body.substr(ts, p - ts));
            } else {
                if (!cf_skip_json_value(body, p, 1)) return msgs;
            }
            cf_skip_ws(body, p);
            if (p < body.size() && body[p] == ',') ++p;
        }
        if (has_role && (has_content || !m.tool_calls.empty() || m.role == "tool" || !m.reasoning_content.empty())) {
            msgs.push_back(std::move(m));
        }
    }
    return msgs;
}

static std::string cf_resolve_tool_msg_name(const std::vector<ChatMessage>& msgs, size_t idx) {
    const auto& m = msgs[idx];
    if (!m.name.empty()) return m.name;
    if (!m.tool_call_id.empty()) {
        for (size_t j = idx; j > 0; --j) {
            const auto& prev = msgs[j - 1];
            for (const auto& tc : prev.tool_calls) {
                if (tc.id == m.tool_call_id && !tc.name.empty()) return tc.name;
            }
        }
        return m.tool_call_id;
    }
    return "tool";
}

static std::string cf_muse_render_atem(const ToolCall& tc) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + cf_muse_esc_attr(tc.name) + "\">\n";
    std::vector<std::pair<std::string, std::string>> kvs;
    if (cf_parse_json_object_kv(tc.arguments, kvs)) {
        for (const auto& kv : kvs) {
            std::string sv = cf_muse_esc(cf_json_raw_to_xml_text(kv.second));
            out += "<atem:parameter name=\"" + cf_muse_esc_attr(kv.first) + "\">" + sv + "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

static std::string cf_muse_fn_line(const ToolDef& td) {
    std::string p_str = trim_ws(td.parameters_raw);
    bool is_empty_obj = p_str.empty();
    if (!is_empty_obj && p_str.size() >= 2 && p_str.front() == '{' && p_str.back() == '}') {
        is_empty_obj = trim_ws(p_str.substr(1, p_str.size() - 2)).empty();
    }
    if (is_empty_obj) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (p_str.size() >= 2 && p_str.front() == '{' && p_str.back() == '}' &&
               p_str.find("\"additionalProperties\"") == std::string::npos) {
        p_str = p_str.substr(0, p_str.size() - 1) + ", \"additionalProperties\": false}";
    }
    return "\n{\"name\": " + cf_muse_esc("\"" + json_escape(td.name) + "\"") +
           ", \"description\": " + cf_muse_esc("\"" + json_escape(td.description) + "\"") +
           ", \"parameters\": " + cf_muse_esc(p_str) + "}";
}

static std::string cf_muse_render_tool_defs(const std::vector<ToolDef>& tools, const ToolChoiceSpec& tc) {
    std::string out =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n"
        "{\"name\": \"\", \"description\": \"\"}\n"
        "// Function schemas";
    for (const auto& td : tools) out += cf_muse_fn_line(td);
    out +=
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
        "that can span\n"
        "\"multiple\" lines\n"
        "</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    if (tc.mode == ToolChoiceMode::Required) {
        out += "\nYou must invoke at least one of the available tools in your response.";
    } else if (tc.mode == ToolChoiceMode::Specific && !tc.function_name.empty()) {
        out += "\nYou must invoke the tool \"" + cf_muse_esc_header(tc.function_name) + "\" in your response.";
    }
    return out;
}

static std::string cf_muse_render_valid_recipients(const std::vector<ToolDef>& tools, bool tools_active) {
    std::string out =
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (tools_active && !tools.empty()) {
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    out +=
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\", ";
    if (tools_active && !tools.empty()) {
        out += "\"[func_name] (e.g., " + cf_muse_esc_header(tools[0].name) + ")\", ";
    }
    out += "\"user\".";
    return out;
}

static bool is_qwen4_xml_tools(const BpeTokenizer& tok, const ModelConfig& C) {
    return C.model_type == "qwen4exp" || C.model_type == "qwen3_5" ||
           C.model_type == "qwen3_5_moe" || tok.use_qwen4_pretok;
}

static std::string cf_qwen_render_tools_block(const std::vector<ToolDef>& tools,
                                              const ToolChoiceSpec& tc,
                                              bool xml_style) {
    std::string out =
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n";
    for (const auto& td : tools) {
        out += td.raw_json + "\n";
    }
    out += "</tools>\n\n";
    if (xml_style) {
        out +=
            "If you choose to call a function, use exactly this format:\n"
            "<tool_call>\n"
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>";
    } else {
        out +=
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n"
            "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
            "</tool_call>";
    }
    if (tc.mode == ToolChoiceMode::Required) {
        out += "\n\nYou must call at least one of the provided tools in your response.";
    } else if (tc.mode == ToolChoiceMode::Specific && !tc.function_name.empty()) {
        out += "\n\nYou must call the function \"" + tc.function_name + "\" in your response.";
    }
    return out;
}

static std::string cf_qwen_render_tool_calls(const std::vector<ToolCall>& calls, bool xml_style) {
    std::string out;
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back('\n');
        const auto& tc = calls[i];
        if (xml_style) {
            out += "<tool_call>\n<function=" + tc.name + ">\n";
            std::vector<std::pair<std::string, std::string>> kvs;
            if (cf_parse_json_object_kv(tc.arguments, kvs)) {
                for (const auto& kv : kvs) {
                    out += "<parameter=" + kv.first + ">\n" + cf_json_raw_to_xml_text(kv.second) + "\n</parameter>\n";
                }
            }
            out += "</function>\n</tool_call>";
        } else {
            std::string args = trim_ws(tc.arguments);
            if (args.empty() || !cf_is_valid_json_value(args)) args = "{}";
            out += "<tool_call>\n{\"name\": \"" + json_escape(tc.name) + "\", \"arguments\": " + args + "}\n</tool_call>";
        }
    }
    return out;
}

static inline std::string muse_started_recipient_for_prompt(const BpeTokenizer& tok,
                                                     const std::vector<ToolDef>& tools,
                                                     const ToolChoiceSpec& tc,
                                                     bool enable_think,
                                                     int reasoning_strength) {
    if (!is_muse_template(tok)) return "";
    bool tools_active = !tools.empty() && tc.mode != ToolChoiceMode::None;
    if (tools_active) {
        if (tc.mode == ToolChoiceMode::Specific && !tc.function_name.empty() && reasoning_strength == 0) {
            return tc.function_name;
        }
        return ""; // prompt ends with "<|start|>assistant" so model chooses to=self/commentary/<fn>/user
    }
    bool eff_think = (reasoning_strength == 0) ? false : enable_think;
    return eff_think ? "self" : "user";
}

static std::string cf_nemotron_render_extra_keys(const std::string& obj_json,
                                                 const std::vector<std::string>& handled) {
    std::vector<std::pair<std::string, std::string>> kvs;
    if (!cf_parse_json_object_kv(obj_json, kvs)) return "";
    std::string out;
    for (const auto& kv : kvs) {
        bool skip = false;
        for (const auto& hk : handled) {
            if (kv.first == hk) { skip = true; break; }
        }
        if (skip) continue;
        std::string vt = trim_ws(kv.second);
        std::string rendered = (!vt.empty() && (vt[0] == '{' || vt[0] == '['))
                                   ? vt
                                   : cf_json_raw_to_xml_text(vt);
        out += "\n<" + kv.first + ">" + rendered + "</" + kv.first + ">";
    }
    return out;
}

// Exact Nemotron-Labs-Cascade-3 XML tools schema block (matches chat_template.jinja lines 1-94 byte-for-byte)
static std::string cf_nemotron_render_tools_block(const std::vector<ToolDef>& tools,
                                                  const ToolChoiceSpec& tc) {
    std::string out = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const auto& td : tools) {
        out += "\n<function>\n<name>" + td.name + "</name>";
        if (td.has_description || !td.description.empty()) {
            out += "\n<description>" + trim_ws(td.description) + "</description>";
        }
        out += "\n<parameters>";
        std::string props_raw;
        if (parse_json_raw_field(td.parameters_raw, "properties", props_raw) &&
            !props_raw.empty() && props_raw[0] == '{') {
            std::vector<std::pair<std::string, std::string>> prop_kvs;
            if (cf_parse_json_object_kv(props_raw, prop_kvs)) {
                for (const auto& pkv : prop_kvs) {
                    out += "\n<parameter>";
                    out += "\n<name>" + pkv.first + "</name>";
                    if (!pkv.second.empty() && pkv.second[0] == '{') {
                        std::string f_raw;
                        if (parse_json_raw_field(pkv.second, "type", f_raw)) {
                            out += "\n<type>" + cf_json_raw_to_xml_text(f_raw) + "</type>";
                        }
                        if (parse_json_raw_field(pkv.second, "description", f_raw)) {
                            out += "\n<description>" + trim_ws(cf_json_raw_to_xml_text(f_raw)) + "</description>";
                        }
                        if (parse_json_raw_field(pkv.second, "enum", f_raw)) {
                            out += "\n<enum>" + trim_ws(f_raw) + "</enum>";
                        }
                        out += cf_nemotron_render_extra_keys(pkv.second, {"name", "type", "description", "enum"});
                    }
                    out += "\n</parameter>";
                }
            }
        }
        out += cf_nemotron_render_extra_keys(td.parameters_raw, {"type", "properties", "required"});
        std::string req_raw;
        if (parse_json_raw_field(td.parameters_raw, "required", req_raw)) {
            out += "\n<required>" + trim_ws(req_raw) + "</required>";
        }
        out += "\n</parameters>";
        if (!td.fn_raw.empty()) {
            out += cf_nemotron_render_extra_keys(td.fn_raw, {"type", "name", "description", "parameters"});
        }
        out += "\n</function>";
    }
    out += "\n</tools>";
    out +=
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>";
    if (tc.mode == ToolChoiceMode::Required) {
        out += "\n\nYou must call at least one of the provided functions in your response.";
    } else if (tc.mode == ToolChoiceMode::Specific && !tc.function_name.empty()) {
        out += "\n\nYou must call the function \"" + tc.function_name + "\" in your response.";
    }
    return out;
}

static std::string cf_nemotron_render_message_range(const std::vector<ChatMessage>& msgs,
                                                    size_t start_idx,
                                                    bool enable_think,
                                                    int reasoning_strength) {
    std::string s;
    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "assistant") {
            std::string rc_trim = trim_ws(m.reasoning_content);
            std::string content;
            if (!rc_trim.empty()) {
                content = "<think>" + rc_trim + "</think>" + trim_ws(m.content);
            } else {
                content = m.content;
                if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                    content = "<think></think>" + content;
                }
            }
            if (!m.tool_calls.empty()) {
                s += "<|im_start|>assistant\n";
                std::string ct = trim_ws(content);
                if (!ct.empty()) s += ct + "\n";
                else s += "<think></think>";
                for (const auto& tc : m.tool_calls) {
                    s += "<tool_call>\n<function=" + tc.name + ">\n";
                    std::vector<std::pair<std::string, std::string>> kvs;
                    if (cf_parse_json_object_kv(tc.arguments, kvs)) {
                        for (const auto& kv : kvs) {
                            std::string vt = trim_ws(kv.second);
                            std::string av = (!vt.empty() && (vt[0] == '{' || vt[0] == '['))
                                                 ? vt
                                                 : cf_json_raw_to_xml_text(vt);
                            s += "<parameter=" + kv.first + ">\n" + av + "\n</parameter>\n";
                        }
                    }
                    s += "</function>\n</tool_call>\n";
                }
                s += "<|im_end|>\n";
            } else {
                s += "<|im_start|>assistant\n" + trim_ws(content) + "<|im_end|>\n";
            }
        } else if (m.role == "tool") {
            s += "<|im_start|>tool\n";
            while (i < msgs.size() && msgs[i].role == "tool") {
                s += "<tool_response>\n" + msgs[i].content + "\n</tool_response>\n";
                if (i + 1 < msgs.size() && msgs[i + 1].role == "tool") ++i;
                else break;
            }
            s += "<|im_end|>\n";
        } else {
            std::string role = (m.role == "developer") ? "system" : m.role;
            s += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    bool eff_think = (reasoning_strength == 0) ? false : enable_think;
    s += eff_think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
    return s;
}

// Multi-family chat prompt formatter with native Nemotron-Cascade-3, Muse Harmony/Atem & Qwen3/Qwen4 tool calling.
static std::string format_chat_msgs_ex(const BpeTokenizer& tok,
                                       const ModelConfig& C,
                                       const std::vector<ChatMessage>& msgs,
                                       const std::vector<ToolDef>& tools,
                                       const ToolChoiceSpec& tool_choice,
                                       bool enable_think = false,
                                       int reasoning_strength = -1) {
    const bool tools_active = !tools.empty() && tool_choice.mode != ToolChoiceMode::None;

    // 0b. NVIDIA-Nemotron-Labs-Dory2.0-4B (dory2): exact chat_template.jinja
    //     (no leading <s>, tool_response wrapped inside <|im_start|>user, trailing \n after <think>)
    if (C.model_type == "dory2" || C.is_dory2) {
        std::string sys_msg;
        size_t start_m = 0;
        if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
            sys_msg = msgs[0].content;
            start_m = 1;
        }
        std::string s = "<|im_start|>system\n" + sys_msg;
        if (tools_active) {
            if (!sys_msg.empty()) s += "\n\n";
            s += cf_nemotron_render_tools_block(tools, tool_choice);
        }
        s += "<|im_end|>\n";
        std::string body = cf_nemotron_render_message_range(msgs, start_m, enable_think, reasoning_strength);
        // Adapt Cascade-3 helper differences to exact Dory2 chat_template.jinja
        size_t p = 0;
        while ((p = body.find("<|im_start|>tool\n", p)) != std::string::npos) {
            body.replace(p, 17, "<|im_start|>user\n");
            p += 17;
        }
        if (body.size() >= 7 && body.compare(body.size() - 7, 7, "<think>") == 0) {
            body.push_back('\n');
        }
        s += body;
        return s;
    }

    // 0. Nemotron-Labs-Cascade-3 (nemotron_h_moe): exact chat_template.jinja + BOS <s>
    if (is_nemotron_cascade_template(tok, C)) {
        std::string s = (tok.token_to_id("<s>") >= 0) ? "<s>" : "";
        std::string sys_msg;
        size_t start_m = 0;
        if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
            sys_msg = msgs[0].content;
            start_m = 1;
        }
        s += "<|im_start|>system\n" + sys_msg;
        if (tools_active) {
            if (!sys_msg.empty()) s += "\n\n";
            s += cf_nemotron_render_tools_block(tools, tool_choice);
        }
        s += "<|im_end|>\n";
        s += cf_nemotron_render_message_range(msgs, start_m, enable_think, reasoning_strength);
        return s;
    }

    // 1. Qwen2.5 / Qwen3 / Qwen3.5 / Qwen4 / ChatML (<|im_start|>)
    if (tok.token_to_id("<|im_start|>") >= 0) {
        const bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        const bool xml_tools = is_qwen4_xml_tools(tok, C);
        const bool qwen4_tool_role = (C.model_type == "qwen4exp");
        std::string s;
        size_t start_m = 0;

        if (tools_active) {
            std::string sys_txt;
            if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
                sys_txt = msgs[0].content;
                start_m = 1;
            }
            if (!sys_txt.empty()) sys_txt += "\n\n";
            sys_txt += cf_qwen_render_tools_block(tools, tool_choice, xml_tools);
            s += "<|im_start|>system\n" + sys_txt + "<|im_end|>\n";
        }

        for (size_t i = start_m; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.role == "tool") {
                if (qwen4_tool_role) {
                    s += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
                } else {
                    // Qwen3 / Hermes: group consecutive role:"tool" messages under one <|im_start|>user turn
                    s += "<|im_start|>user";
                    while (i < msgs.size() && msgs[i].role == "tool") {
                        s += "\n<tool_response>\n" + msgs[i].content + "\n</tool_response>";
                        if (i + 1 < msgs.size() && msgs[i + 1].role == "tool") ++i;
                        else break;
                    }
                    s += "<|im_end|>\n";
                }
            } else if (m.role == "assistant") {
                s += "<|im_start|>assistant\n";
                if (is_q3_think && m.content.find("<think>") == std::string::npos && m.content.find("</think>") == std::string::npos) {
                    if (!m.reasoning_content.empty()) {
                        s += "<think>\n" + m.reasoning_content + "\n</think>\n\n";
                    } else {
                        s += "<think>\n\n</think>\n\n";
                    }
                }
                s += m.content;
                if (!m.tool_calls.empty()) {
                    if (!m.content.empty()) s.push_back('\n');
                    s += cf_qwen_render_tool_calls(m.tool_calls, xml_tools);
                }
                s += "<|im_end|>\n";
            } else {
                std::string role = (m.role == "developer") ? "system" : m.role;
                s += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
            }
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) {
            s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return s;
    }

    // 2. Muse-Glimmer-1.5 (Native Harmony / Atem)
    if (is_muse_template(tok)) {
        std::string s = (tok.token_to_id("<|begin_of_text|>") >= 0) ? "<|begin_of_text|>" : "";
        std::string sys_extra;
        size_t start_m = 0;
        if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
            sys_extra = msgs[0].content;
            start_m = 1;
        }
        std::string sys_body = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                               "Knowledge cutoff: 2026-02-28.";
        if (!sys_extra.empty()) sys_body += "\n\n" + cf_muse_esc(sys_extra);
        if (tools_active) {
            sys_body += "\n\n" + cf_muse_render_tool_defs(tools, tool_choice);
        }
        std::string sys_low = cf_to_lower_ascii(sys_extra);
        if (sys_low.find("reasoning strength:") == std::string::npos) {
            int rs = (reasoning_strength >= 0 && reasoning_strength <= 10) ? reasoning_strength : 8;
            sys_body += "\n\nReasoning strength: " + std::to_string(rs) + ".";
        }
        if (sys_low.find("# valid recipients:") == std::string::npos) {
            sys_body += "\n\n" + cf_muse_render_valid_recipients(tools, tools_active);
        }
        s += "<|start|>system<|message|>" + sys_body + "<|eot|>";

        for (size_t i = start_m; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            const char* end_tok = (i + 1 < msgs.size() && msgs[i + 1].role == m.role) ? "<|eom|>" : "<|eot|>";
            if (m.role == "tool") {
                std::string tname = cf_resolve_tool_msg_name(msgs, i);
                s += "<|start|>tool " + cf_muse_esc_header(tname) +
                     "<|message|><tool_output name=\"" + cf_muse_esc_attr(tname) + "\">\n" +
                     cf_muse_esc(m.content) + "\n</tool_output><|eot|>";
            } else if (m.role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    s += "<|start|>assistant to=self<|message|>" + cf_muse_esc(m.reasoning_content) + "<|eom|>";
                }
                std::string body = cf_muse_esc(m.content);
                if (!m.tool_calls.empty()) {
                    if (!body.empty()) {
                        s += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                    }
                    for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                        const char* et = (j + 1 < m.tool_calls.size()) ? "<|eom|>" : end_tok;
                        s += "<|start|>assistant to=" + cf_muse_esc_header(m.tool_calls[j].name) +
                             "<|message|>" + cf_muse_render_atem(m.tool_calls[j]) + et;
                    }
                } else {
                    s += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
                }
            } else {
                s += "<|start|>" + m.role + "<|message|>" + cf_muse_esc(m.content) + "<|eot|>";
            }
        }
        if (tools_active) {
            if (tool_choice.mode == ToolChoiceMode::Specific && !tool_choice.function_name.empty() && reasoning_strength == 0) {
                s += "<|start|>assistant to=" + cf_muse_esc_header(tool_choice.function_name) + "<|message|>";
            } else {
                s += "<|start|>assistant";
            }
        } else {
            bool eff_think = (reasoning_strength == 0) ? false : enable_think;
            s += eff_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>";
        }
        return s;
    }

    // 3. Other model families (GLM-4, Gemma-4, Mistral, Llama-3, fallback): flatten cleanly using Hermes format
    std::vector<std::pair<std::string, std::string>> flat;
    flat.reserve(msgs.size() + 1);
    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "tool") {
            std::string body = "<tool_response>\n" + m.content + "\n</tool_response>";
            flat.push_back({"user", std::move(body)});
        } else if (m.role == "assistant") {
            std::string body = m.content;
            if (!m.tool_calls.empty()) {
                if (!body.empty()) body.push_back('\n');
                body += cf_qwen_render_tool_calls(m.tool_calls, false);
            }
            flat.push_back({"assistant", std::move(body)});
        } else {
            flat.push_back({m.role, m.content});
        }
    }
    if (tools_active) {
        std::string note = cf_qwen_render_tools_block(tools, tool_choice, false);
        if (!flat.empty() && (flat[0].first == "system" || flat[0].first == "developer")) {
            flat[0].second += "\n\n" + note;
        } else {
            flat.insert(flat.begin(), {"system", std::move(note)});
        }
    }
    return format_chat_msgs(tok, C, flat, enable_think, reasoning_strength);
}

// Strips whitespace outside JSON string literals so clients that JSON.parse + re-serialize tool_calls
// (e.g. Python json.dumps adding spaces after ':' and ',') still hit 100% prefix cache!
static inline std::string cf_minify_json_ws(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_str = false;
    bool esc = false;
    for (char c : s) {
        if (in_str) {
            out.push_back(c);
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
        } else {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
            if (c == '"') in_str = true;
            out.push_back(c);
        }
    }
    return out;
}

static inline bool cf_tool_calls_equal(const std::vector<ToolCall>& a, const std::vector<ToolCall>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].name != b[i].name) return false;
        if (cf_minify_json_ws(a[i].arguments) != cf_minify_json_ws(b[i].arguments)) return false;
    }
    return true;
}

// Verifies whether req_msgs[0..cached_msgs.size()-1] is an exact prefix match of cached_msgs so
// raw KV-cached assistant tokens (preserving exact model formatting, recipient, and whitespace) can be reused.
static inline bool chat_messages_match_for_cache(const std::vector<ChatMessage>& req_msgs,
                                                 const std::vector<ChatMessage>& cached_msgs) {
    if (cached_msgs.empty() || req_msgs.size() <= cached_msgs.size()) return false;
    for (size_t i = 0; i < cached_msgs.size(); ++i) {
        const auto& rm = req_msgs[i];
        const auto& cm = cached_msgs[i];
        if (rm.role != cm.role) return false;
        if (rm.role == "assistant") {
            if (trim_ws(rm.content) != trim_ws(cm.content)) return false;
            if (!cf_tool_calls_equal(rm.tool_calls, cm.tool_calls)) return false;
            // Clients may replay reasoning_content verbatim OR omit it (or send whitespace-only) on subsequent turns
            if (!trim_ws(rm.reasoning_content).empty()) {
                if (trim_ws(cm.reasoning_content).empty()) return false;
                if (trim_ws(rm.reasoning_content) != trim_ws(cm.reasoning_content)) return false;
            }
        } else {
            if (rm.content != cm.content || rm.name != cm.name || rm.tool_call_id != cm.tool_call_id) {
                return false;
            }
        }
    }
    return true;
}

// Formats ONLY the new suffix msgs[start_idx..] after a KV-cached assistant turn for Muse / Qwen tool loops,
// preserving 100% exact prefix KV cache reuse across multi-turn agent tool replays (even on DeltaNet/SWA).
static inline bool format_chat_suffix_ex(const BpeTokenizer& tok,
                                         const ModelConfig& C,
                                         const std::vector<ChatMessage>& msgs,
                                         size_t start_idx,
                                         const std::vector<ToolDef>& tools,
                                         const ToolChoiceSpec& tool_choice,
                                         bool enable_think,
                                         int reasoning_strength,
                                         bool prev_ended_with_eos,
                                         std::string& out_suffix) {
    out_suffix.clear();
    if (start_idx >= msgs.size()) return false;
    const bool tools_active = !tools.empty() && tool_choice.mode != ToolChoiceMode::None;

    if (C.model_type == "dory2" || C.is_dory2) {
        std::string s = prev_ended_with_eos ? "\n" : "<|im_end|>\n";
        std::string body = cf_nemotron_render_message_range(msgs, start_idx, enable_think, reasoning_strength);
        size_t p = 0;
        while ((p = body.find("<|im_start|>tool\n", p)) != std::string::npos) {
            body.replace(p, 17, "<|im_start|>user\n");
            p += 17;
        }
        if (body.size() >= 7 && body.compare(body.size() - 7, 7, "<think>") == 0) body.push_back('\n');
        out_suffix = s + body;
        return true;
    }
    if (is_nemotron_cascade_template(tok, C)) {
        std::string s = prev_ended_with_eos ? "\n" : "<|im_end|>\n";
        s += cf_nemotron_render_message_range(msgs, start_idx, enable_think, reasoning_strength);
        out_suffix = std::move(s);
        return true;
    }

    if (tok.token_to_id("<|im_start|>") >= 0) {
        const bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        const bool xml_tools = is_qwen4_xml_tools(tok, C);
        const bool qwen4_tool_role = (C.model_type == "qwen4exp");
        std::string s = prev_ended_with_eos ? "\n" : "<|im_end|>\n";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.role == "tool") {
                if (qwen4_tool_role) {
                    s += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
                } else {
                    s += "<|im_start|>user";
                    while (i < msgs.size() && msgs[i].role == "tool") {
                        s += "\n<tool_response>\n" + msgs[i].content + "\n</tool_response>";
                        if (i + 1 < msgs.size() && msgs[i + 1].role == "tool") ++i;
                        else break;
                    }
                    s += "<|im_end|>\n";
                }
            } else if (m.role == "assistant") {
                s += "<|im_start|>assistant\n";
                if (is_q3_think && m.content.find("<think>") == std::string::npos && m.content.find("</think>") == std::string::npos) {
                    if (!m.reasoning_content.empty()) s += "<think>\n" + m.reasoning_content + "\n</think>\n\n";
                    else s += "<think>\n\n</think>\n\n";
                }
                s += m.content;
                if (!m.tool_calls.empty()) {
                    if (!m.content.empty()) s.push_back('\n');
                    s += cf_qwen_render_tool_calls(m.tool_calls, xml_tools);
                }
                s += "<|im_end|>\n";
            } else {
                std::string role = (m.role == "developer") ? "system" : m.role;
                s += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
            }
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        out_suffix = std::move(s);
        return true;
    }

    if (is_muse_template(tok)) {
        std::string s = prev_ended_with_eos ? "" : "<|eot|>";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            const char* end_tok = (i + 1 < msgs.size() && msgs[i + 1].role == m.role) ? "<|eom|>" : "<|eot|>";
            if (m.role == "tool") {
                std::string tname = cf_resolve_tool_msg_name(msgs, i);
                s += "<|start|>tool " + cf_muse_esc_header(tname) +
                     "<|message|><tool_output name=\"" + cf_muse_esc_attr(tname) + "\">\n" +
                     cf_muse_esc(m.content) + "\n</tool_output><|eot|>";
            } else if (m.role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    s += "<|start|>assistant to=self<|message|>" + cf_muse_esc(m.reasoning_content) + "<|eom|>";
                }
                std::string body = cf_muse_esc(m.content);
                if (!m.tool_calls.empty()) {
                    if (!body.empty()) s += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                    for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                        const char* et = (j + 1 < m.tool_calls.size()) ? "<|eom|>" : end_tok;
                        s += "<|start|>assistant to=" + cf_muse_esc_header(m.tool_calls[j].name) +
                             "<|message|>" + cf_muse_render_atem(m.tool_calls[j]) + et;
                    }
                } else {
                    s += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
                }
            } else {
                s += "<|start|>" + m.role + "<|message|>" + cf_muse_esc(m.content) + "<|eot|>";
            }
        }
        if (tools_active) {
            if (tool_choice.mode == ToolChoiceMode::Specific && !tool_choice.function_name.empty() && reasoning_strength == 0) {
                s += "<|start|>assistant to=" + cf_muse_esc_header(tool_choice.function_name) + "<|message|>";
            } else {
                s += "<|start|>assistant";
            }
        } else {
            bool eff_think = (reasoning_strength == 0) ? false : enable_think;
            s += eff_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>";
        }
        out_suffix = std::move(s);
        return true;
    }

    return false;
}

// =============================================================================
// Muse-Glimmer-1.5 <atem:function_calls> & Qwen3/Qwen4 <tool_call> Parsers
// =============================================================================

static bool cf_parse_xml_name_attr(const std::string& tag_inner, std::string& out_name) {
    size_t np = tag_inner.find("name=");
    if (np == std::string::npos) return false;
    size_t q = np + 5;
    while (q < tag_inner.size() && (tag_inner[q] == ' ' || tag_inner[q] == '\t')) ++q;
    if (q >= tag_inner.size() || (tag_inner[q] != '"' && tag_inner[q] != '\'')) return false;
    char quote = tag_inner[q++];
    size_t qe = tag_inner.find(quote, q);
    if (qe == std::string::npos) return false;
    out_name = cf_unescape_html_attr(tag_inner.substr(q, qe - q));
    return !out_name.empty();
}

static std::string cf_build_args_json_from_pairs(const std::string& fn_name,
                                                 const std::vector<std::pair<std::string, std::string>>& raw_params,
                                                 const std::vector<ToolDef>& tools) {
    std::string out = "{";
    for (size_t i = 0; i < raw_params.size(); ++i) {
        if (i > 0) out.push_back(',');
        std::string stype = cf_find_tool_param_type(tools, fn_name, raw_params[i].first);
        out += "\"" + json_escape(raw_params[i].first) + "\":" + cf_xml_val_to_json_value(raw_params[i].second, stype);
    }
    out.push_back('}');
    return out;
}

// Parses one or more <atem:invoke name="...">...</atem:invoke> inside `chunk`.
// Returns number of valid tool calls extracted.
static size_t cf_parse_atem_invokes_in_span(const std::string& chunk,
                                            const std::vector<ToolDef>& tools,
                                            std::vector<ToolCall>& out_calls) {
    size_t added = 0;
    size_t pos = 0;
    while (pos < chunk.size()) {
        size_t is = chunk.find("<atem:invoke", pos);
        if (is == std::string::npos) break;
        size_t gt = chunk.find('>', is + 12);
        if (gt == std::string::npos) break;
        size_t ie = chunk.find("</atem:invoke>", gt + 1);
        if (ie == std::string::npos) break; // unclosed invoke -> malformed, do not emit

        std::string fn_name;
        if (cf_parse_xml_name_attr(chunk.substr(is + 12, gt - (is + 12)), fn_name)) {
            std::string inner = chunk.substr(gt + 1, ie - (gt + 1));
            std::vector<std::pair<std::string, std::string>> params;
            size_t pp = 0;
            bool malformed_param = false;
            while (pp < inner.size()) {
                size_t ps = inner.find("<atem:parameter", pp);
                if (ps == std::string::npos) break;
                size_t pgt = inner.find('>', ps + 15);
                if (pgt == std::string::npos) { malformed_param = true; break; }
                size_t pe = inner.find("</atem:parameter>", pgt + 1);
                if (pe == std::string::npos) { malformed_param = true; break; }
                std::string pname;
                if (cf_parse_xml_name_attr(inner.substr(ps + 15, pgt - (ps + 15)), pname)) {
                    params.push_back({std::move(pname), inner.substr(pgt + 1, pe - (pgt + 1))});
                }
                pp = pe + 17;
            }
            if (!malformed_param) {
                std::string args_json = cf_build_args_json_from_pairs(fn_name, params, tools);
                if (cf_is_valid_json_value(args_json)) {
                    out_calls.push_back(ToolCall{cf_next_tool_call_id(), std::move(fn_name), std::move(args_json)});
                    ++added;
                }
            }
        }
        pos = ie + 14;
    }
    return added;
}

// Extracts <atem:function_calls>...</atem:function_calls> (or bare <atem:invoke>...</atem:invoke>)
// from a Muse segment body, placing any non-tool text into out_remaining.
static size_t parse_atem_blocks(const std::string& body,
                                const std::vector<ToolDef>& tools,
                                std::vector<ToolCall>& out_calls,
                                std::string& out_remaining) {
    out_remaining.clear();
    size_t total_added = 0;
    size_t pos = 0;
    while (pos < body.size()) {
        size_t fs = body.find("<atem:function_calls>", pos);
        size_t iv = body.find("<atem:invoke", pos);
        if (fs == std::string::npos && iv == std::string::npos) {
            out_remaining.append(body, pos, body.size() - pos);
            break;
        }
        if (fs != std::string::npos && (iv == std::string::npos || fs < iv)) {
            out_remaining.append(body, pos, fs - pos);
            size_t fe = body.find("</atem:function_calls>", fs + 21);
            if (fe == std::string::npos) {
                // Unclosed <atem:function_calls>: still check for complete <atem:invoke>...</atem:invoke>
                size_t got = cf_parse_atem_invokes_in_span(body.substr(fs + 21), tools, out_calls);
                total_added += got;
                if (got == 0) out_remaining.append(body, fs, body.size() - fs);
                break;
            }
            std::string span = body.substr(fs + 21, fe - (fs + 21));
            size_t got = cf_parse_atem_invokes_in_span(span, tools, out_calls);
            total_added += got;
            if (got == 0) {
                // Malformed block inside <atem:function_calls> — preserve raw text rather than silently discarding
                out_remaining.append(body, fs, (fe + 22) - fs);
            }
            pos = fe + 22;
        } else {
            // Standalone <atem:invoke ...>...</atem:invoke> without <atem:function_calls> wrapper
            out_remaining.append(body, pos, iv - pos);
            size_t ie = body.find("</atem:invoke>", iv + 12);
            if (ie == std::string::npos) {
                out_remaining.append(body, iv, body.size() - iv);
                break;
            }
            std::string span = body.substr(iv, (ie + 14) - iv);
            size_t got = cf_parse_atem_invokes_in_span(span, tools, out_calls);
            total_added += got;
            if (got == 0) out_remaining.append(span);
            pos = ie + 14;
        }
    }
    return total_added;
}

static inline bool cf_is_muse_recip_char(char c) {
    unsigned char uc = (unsigned char)c;
    return std::isalnum(uc) || c == '_' || c == '.' || c == ':' || c == '-';
}

// Recognizes bare Muse Harmony header directives without <|message|> (e.g. "to=user",
// "<|start|>assistant to=user", "<|start|>assistant") so they are suppressed instead of leaked.
static inline bool cf_is_bare_muse_header(const std::string& raw, bool saw_start = false) {
    std::string s = trim_ws(raw);
    size_t p = 0;
    bool has_start = saw_start;
    if (s.compare(p, 9, "<|start|>") == 0) {
        has_start = true;
        p += 9;
        cf_skip_ws(s, p);
        if (s.compare(p, 9, "assistant") == 0 &&
            (p + 9 == s.size() || std::isspace((unsigned char)s[p + 9]))) {
            p += 9;
            cf_skip_ws(s, p);
        }
    }
    if (p == s.size()) return has_start;
    if (s.compare(p, 3, "to=") == 0) {
        size_t rs = p + 3;
        size_t re = rs;
        while (re < s.size() && cf_is_muse_recip_char(s[re])) ++re;
        if (re > rs && re == s.size()) return true;
    }
    return false;
}

static ParsedAssistantOutput parse_muse_assistant_output(const std::string& raw,
                                                         const std::vector<ToolDef>& tools = {},
                                                         const std::string& started_recipient = "") {
    ParsedAssistantOutput out;
    std::string text = raw;
    for (const char* eot : {"<|eot|>", "<|end_of_text|>"}) {
        size_t ep = text.find(eot);
        if (ep != std::string::npos) text.resize(ep);
    }

    // Split segments on <|eom|> (and also split on bare <|start|>assistant if model omitted <|eom|>)
    std::vector<std::string> segs;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t p_eom = text.find("<|eom|>", pos);
        size_t p_st = (pos + 1 < text.size()) ? text.find("<|start|>assistant", pos + 1) : std::string::npos;
        if (p_eom == std::string::npos && p_st == std::string::npos) {
            segs.push_back(text.substr(pos));
            break;
        }
        if (p_eom != std::string::npos && (p_st == std::string::npos || p_eom <= p_st)) {
            segs.push_back(text.substr(pos, p_eom - pos));
            pos = p_eom + 7;
        } else {
            segs.push_back(text.substr(pos, p_st - pos));
            pos = p_st;
        }
    }

    auto append_joined = [](std::string& dst, const std::string& piece) {
        std::string t = trim_ws(piece);
        if (t.empty()) return;
        if (!dst.empty()) dst.push_back('\n');
        dst += t;
    };

    for (size_t i = 0; i < segs.size(); ++i) {
        std::string s = segs[i];
        size_t sp = 0;
        cf_skip_ws(s, sp);
        bool saw_start = false;
        if (s.compare(sp, 9, "<|start|>") == 0) {
            saw_start = true;
            sp += 9;
            cf_skip_ws(s, sp);
            if (s.compare(sp, 9, "assistant") == 0 &&
                (sp + 9 == s.size() || std::isspace((unsigned char)s[sp + 9]))) {
                sp += 9;
                cf_skip_ws(s, sp);
            }
        }
        std::string recip;
        std::string body;
        bool parsed_header = false;
        if (s.compare(sp, 3, "to=") == 0) {
            size_t rs = sp + 3;
            size_t re = rs;
            while (re < s.size() && !std::isspace((unsigned char)s[re]) && s[re] != '<') ++re;
            size_t mp = re;
            cf_skip_ws(s, mp);
            if (s.compare(mp, 11, "<|message|>") == 0) {
                recip = s.substr(rs, re - rs);
                body = s.substr(mp + 11);
                parsed_header = true;
            }
        } else if (s.compare(sp, 11, "<|message|>") == 0) {
            recip.clear();
            body = s.substr(sp + 11);
            parsed_header = true;
        }
        if (!parsed_header) {
            if (i == 0 && !started_recipient.empty()) {
                recip = started_recipient;
                body = s;
            } else if (trim_ws(s).empty() || cf_is_bare_muse_header(s.substr(sp), saw_start)) {
                continue;
            } else {
                recip = "user";
                body = s;
            }
        }

        std::string rlow = cf_to_lower_ascii(recip);
        if (rlow == "self") {
            append_joined(out.reasoning, body);
            continue;
        }

        std::string remaining;
        size_t n_calls = parse_atem_blocks(body, tools, out.tool_calls, remaining);
        if (rlow == "commentary" || rlow == "user" || rlow == "final") {
            append_joined(out.content, remaining);
        } else if (n_calls == 0 && (rlow.empty() || rlow == "unknown")) {
            append_joined(out.content, remaining);
        }
    }

    out.reasoning = trim_ws(out.reasoning);
    out.content = trim_ws(strip_trailing_ctl_tags(std::move(out.content)));
    return out;
}

// Finds <tag=NAME>, <tag = "NAME">, <tag='NAME'>, etc. starting at `from`.
// Sets out_pos (at '<'), out_gt (at '>'), and out_val (trimmed/unquoted NAME).
static bool cf_find_xml_close_tag(const std::string& s,
                                  size_t from,
                                  const char* tag_name,
                                  size_t& out_start,
                                  size_t& out_end) {
    const size_t tlen = std::strlen(tag_name);
    size_t pos = from;
    while (pos < s.size()) {
        size_t lt = s.find("</", pos);
        if (lt == std::string::npos) return false;
        size_t p = lt + 2;
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
        if (p + tlen <= s.size() && s.compare(p, tlen, tag_name) == 0) {
            size_t q = p + tlen;
            while (q < s.size() && (s[q] == ' ' || s[q] == '\t' || s[q] == '\r' || s[q] == '\n')) ++q;
            if (q < s.size() && s[q] == '>') {
                out_start = lt;
                out_end = q + 1;
                return true;
            }
        }
        pos = lt + 2;
    }
    return false;
}

static inline bool cf_find_xml_kv_tag(const std::string& s,
                                      size_t from,
                                      const char* tag,
                                      size_t& out_pos,
                                      size_t& out_gt,
                                      std::string& out_val) {
    std::string needle = std::string("<") + tag;
    size_t pos = from;
    while (pos < s.size()) {
        size_t lt = s.find(needle, pos);
        if (lt == std::string::npos) return false;
        size_t p = lt + needle.size();
        if (p >= s.size() || !(s[p] == '=' || std::isspace((unsigned char)s[p]))) {
            pos = lt + 1;
            continue;
        }
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
        if (p >= s.size() || s[p] != '=') {
            pos = lt + 1;
            continue;
        }
        ++p;
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
        if (p >= s.size()) return false;
        std::string val;
        if (s[p] == '"' || s[p] == '\'') {
            char q = s[p++];
            size_t qe = s.find(q, p);
            if (qe == std::string::npos) return false;
            val = trim_ws(s.substr(p, qe - p));
            p = qe + 1;
            while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
            if (p >= s.size() || s[p] != '>') {
                pos = lt + 1;
                continue;
            }
        } else {
            size_t gt = s.find('>', p);
            if (gt == std::string::npos) return false;
            val = trim_ws(s.substr(p, gt - p));
            p = gt;
        }
        out_pos = lt;
        out_gt = p;
        out_val = std::move(val);
        return true;
    }
    return false;
}

// Parses inner content of a single <tool_call>...</tool_call> block.
// Supports Hermes/Qwen3 JSON {"name": ..., "arguments": ...} (single object or array)
// AND Qwen3.5/Qwen4/Nemotron-Cascade-3 XML <function=NAME><parameter=K>V</parameter></function> (1 or more).
static bool cf_parse_qwen_tool_call_inner_multi(const std::string& inner_raw,
                                                const std::vector<ToolDef>& tools,
                                                std::vector<ToolCall>& out_calls) {
    std::string inner = trim_ws(inner_raw);
    if (inner.empty()) return false;

    auto parse_json_obj = [&](const std::string& obj, ToolCall& out_tc) -> bool {
        if (obj.empty() || obj[0] != '{' || !cf_is_valid_json_value(obj)) return false;
        std::string fn_name;
        if (!parse_json_string_field(obj, "name", fn_name) || fn_name.empty()) return false;
        std::string args_raw;
        std::string args_json = "{}";
        if (parse_json_raw_field(obj, "arguments", args_raw)) {
            std::string at = trim_ws(args_raw);
            if (at.empty() || at == "null") {
                args_json = "{}";
            } else if (at[0] == '{') {
                if (!cf_is_valid_json_value(at)) return false;
                args_json = std::move(at);
            } else if (at[0] == '"') {
                size_t ap = 0;
                std::string unesc;
                if (!BpeTokenizer::parse_json_str(at, ap, unesc)) return false;
                std::string ut = trim_ws(unesc);
                if (ut.empty()) args_json = "{}";
                else if (ut[0] == '{' && cf_is_valid_json_value(ut)) args_json = std::move(ut);
                else return false;
            } else {
                return false;
            }
        }
        out_tc = ToolCall{cf_next_tool_call_id(), std::move(fn_name), std::move(args_json)};
        return true;
    };

    // Format A: Hermes / Qwen3 JSON object {"name": "...", "arguments": {...} | "..."}
    if (inner[0] == '{') {
        ToolCall tc;
        if (!parse_json_obj(inner, tc)) return false;
        out_calls.push_back(std::move(tc));
        return true;
    }

    // Format A2: JSON array of tool call objects [{"name": ..., "arguments": ...}, ...]
    if (inner[0] == '[' && cf_is_valid_json_value(inner)) {
        std::vector<ToolCall> parsed;
        size_t p = 1;
        while (p < inner.size()) {
            cf_skip_ws(inner, p);
            if (p >= inner.size() || inner[p] == ']') break;
            if (inner[p] == ',') { ++p; continue; }
            size_t es = p;
            if (!cf_skip_json_value(inner, p, 1)) return false;
            ToolCall tc;
            if (!parse_json_obj(trim_ws(inner.substr(es, p - es)), tc)) return false;
            parsed.push_back(std::move(tc));
        }
        if (parsed.empty()) return false;
        for (auto& tc : parsed) out_calls.push_back(std::move(tc));
        return true;
    }

    // Format B: Qwen3.5 / Qwen4 / Nemotron-Cascade-3 XML <function=NAME><parameter=KEY>VAL</parameter></function>
    {
        size_t first_fs = 0, first_gt = 0;
        std::string first_fn;
        if (cf_find_xml_kv_tag(inner, 0, "function", first_fs, first_gt, first_fn)) {
            std::vector<ToolCall> parsed;
            size_t fpos = 0;
            while (fpos < inner.size()) {
                size_t fs = 0, gt = 0;
                std::string fn_name;
                if (!cf_find_xml_kv_tag(inner, fpos, "function", fs, gt, fn_name)) break;
                size_t fe = 0, fe_end = 0;
                bool has_full = cf_find_xml_close_tag(inner, gt + 1, "function", fe, fe_end);
                size_t next_fn_pos = 0, next_fn_gt = 0;
                std::string next_fn_name;
                bool has_next_fn = cf_find_xml_kv_tag(inner, gt + 1, "function", next_fn_pos, next_fn_gt, next_fn_name);
                // Prefer canonical </function> unless missing or belonging to a later <function=...> block;
                // fall back to abbreviated </func> / </fn> close tags emitted by Nemotron/Qwen models.
                if (!has_full || (has_next_fn && next_fn_pos < fe)) {
                    static constexpr const char* kAltFnClose[] = {"func", "fn"};
                    bool found_alt = false;
                    size_t alt_s = std::string::npos, alt_e = std::string::npos;
                    for (const char* nm : kAltFnClose) {
                        size_t cs = 0, ce = 0;
                        if (cf_find_xml_close_tag(inner, gt + 1, nm, cs, ce)) {
                            if ((!has_next_fn || cs < next_fn_pos) && (!found_alt || cs < alt_s)) {
                                found_alt = true;
                                alt_s = cs;
                                alt_e = ce;
                            }
                        }
                    }
                    if (found_alt) {
                        fe = alt_s;
                        fe_end = alt_e;
                        has_full = true;
                    }
                }
                if (!has_full) return false;
                if (fn_name.empty()) return false;

                std::string fbody = inner.substr(gt + 1, fe - (gt + 1));
                std::vector<std::pair<std::string, std::string>> params;
                size_t pp = 0;
                while (pp < fbody.size()) {
                    size_t ps = 0, pgt = 0;
                    std::string pname;
                    if (!cf_find_xml_kv_tag(fbody, pp, "parameter", ps, pgt, pname)) break;
                    // Track nested <parameter=...>...</parameter> depth so literal XML inside
                    // values (e.g. write_file content) stays intact, while genuinely unclosed
                    // </parameter> recovers cleanly at the next <parameter=...> or </function>.
                    size_t first_pe = std::string::npos, first_pe_end = std::string::npos;
                    bool has_first_pe = cf_find_xml_close_tag(fbody, pgt + 1, "parameter", first_pe, first_pe_end);
                    size_t first_nps = 0, first_ngt = 0;
                    std::string first_nname;
                    bool has_first_np = cf_find_xml_kv_tag(fbody, pgt + 1, "parameter", first_nps, first_ngt, first_nname);
                    size_t matched_pe = std::string::npos;
                    size_t matched_pe_end = std::string::npos;
                    if (has_first_pe) {
                        size_t scan = pgt + 1;
                        int depth = 1;
                        while (scan < fbody.size()) {
                            size_t c_pos = std::string::npos, c_end = std::string::npos;
                            bool has_c = cf_find_xml_close_tag(fbody, scan, "parameter", c_pos, c_end);
                            size_t o_pos = 0, o_gt = 0;
                            std::string o_name;
                            bool has_o = cf_find_xml_kv_tag(fbody, scan, "parameter", o_pos, o_gt, o_name);
                            if (has_o && (!has_c || o_pos < c_pos)) {
                                ++depth;
                                scan = o_gt + 1;
                            } else if (has_c) {
                                --depth;
                                if (depth == 0) { matched_pe = c_pos; matched_pe_end = c_end; break; }
                                scan = c_end;
                            } else {
                                break;
                            }
                        }
                    }
                    size_t val_end = 0;
                    size_t next_pp = 0;
                    if (matched_pe != std::string::npos) {
                        val_end = matched_pe;
                        next_pp = matched_pe_end;
                    } else if (!has_first_pe) {
                        // Unclosed </parameter>: recover cleanly at next <parameter=...> or end of <function> body
                        val_end = has_first_np ? first_nps : fbody.size();
                        next_pp = val_end;
                    } else if (has_first_np && first_nps < first_pe &&
                               first_nname != pname &&
                               (first_nps == 0 || fbody[first_nps - 1] == '\n' || fbody[first_nps - 1] == '\r' || fbody[first_nps - 1] == '>')) {
                        // Missing </parameter> right before the next <parameter=...> at line boundary
                        val_end = first_nps;
                        next_pp = first_nps;
                    } else {
                        // Unbalanced literal <parameter=...> inside a single closed parameter value
                        val_end = first_pe;
                        next_pp = first_pe_end;
                    }
                    std::string pval = fbody.substr(pgt + 1, val_end - (pgt + 1));
                    // Template wraps parameter values with one leading \n and one trailing \n;
                    // strip at most one leading [ \t]*\r?\n and one trailing \r?\n[ \t]* so indented
                    // closing tags (e.g. "\n        </parameter>") never leak whitespace into paths/args
                    // while preserving intentional interior indentation and single-line inline spaces.
                    {
                        size_t lp = 0;
                        while (lp < pval.size() && (pval[lp] == ' ' || pval[lp] == '\t')) ++lp;
                        if (lp + 1 < pval.size() && pval[lp] == '\r' && pval[lp + 1] == '\n') {
                            pval.erase(0, lp + 2);
                        } else if (lp < pval.size() && pval[lp] == '\n') {
                            pval.erase(0, lp + 1);
                        }
                    }
                    {
                        size_t rp = pval.size();
                        while (rp > 0 && (pval[rp - 1] == ' ' || pval[rp - 1] == '\t')) --rp;
                        if (rp >= 2 && pval[rp - 2] == '\r' && pval[rp - 1] == '\n') {
                            pval.resize(rp - 2);
                        } else if (rp >= 1 && pval[rp - 1] == '\n') {
                            pval.resize(rp - 1);
                        }
                    }
                    if (!pname.empty()) params.push_back({std::move(pname), std::move(pval)});
                    pp = next_pp;
                }
                std::string args_json = cf_build_args_json_from_pairs(fn_name, params, tools);
                if (!cf_is_valid_json_value(args_json)) return false;
                parsed.push_back(ToolCall{cf_next_tool_call_id(), std::move(fn_name), std::move(args_json)});
                fpos = fe_end;
            }
            if (parsed.empty()) return false;
            for (auto& tc : parsed) out_calls.push_back(std::move(tc));
            return true;
        }
    }

    return false;
}

static inline bool cf_parse_qwen_tool_call_inner(const std::string& inner_raw,
                                                 const std::vector<ToolDef>& tools,
                                                 ToolCall& out_tc) {
    std::vector<ToolCall> calls;
    if (!cf_parse_qwen_tool_call_inner_multi(inner_raw, tools, calls) || calls.empty()) return false;
    out_tc = std::move(calls[0]);
    return true;
}

// [v2.7.1] Scan s[start..limit) for the earliest "<tool_call>" that parses as a valid
// Qwen JSON/XML tool call without prose inside the tag opening. Used ONLY when <think>
// was never closed before EOF / stop tag so valid <tool_call> blocks aren't swallowed.
static inline size_t cf_find_valid_qwen_tool_call(const std::string& s,
                                                  size_t start,
                                                  size_t limit,
                                                  const std::vector<ToolDef>& tools) {
    size_t scan = start;
    while (scan < limit) {
        size_t p_tc = s.find("<tool_call>", scan);
        if (p_tc == std::string::npos || p_tc >= limit) return std::string::npos;
        size_t inner_start = p_tc + 11;
        size_t te = s.find("</tool_call>", inner_start);
        size_t end_bound = (te != std::string::npos && te < limit) ? te : limit;
        // If another <tool_call> opens before this candidate closes, skip to the tighter one
        size_t nested = s.find("<tool_call>", inner_start);
        if (nested != std::string::npos && nested < end_bound) {
            scan = nested;
            continue;
        }
        size_t first_nw = inner_start;
        while (first_nw < end_bound &&
               (s[first_nw] == ' ' || s[first_nw] == '\n' || s[first_nw] == '\r' || s[first_nw] == '\t')) {
            ++first_nw;
        }
        if (first_nw < end_bound) {
            char c = s[first_nw];
            if (c == '<' || c == '{' || c == '[' || c == '`') {
                std::string inner = (te != std::string::npos && te < limit)
                    ? s.substr(inner_start, te - inner_start)
                    : strip_trailing_ctl_tags(s.substr(inner_start, limit - inner_start));
                std::vector<ToolCall> probe;
                if (cf_parse_qwen_tool_call_inner_multi(inner, tools, probe) && !probe.empty()) {
                    return p_tc;
                }
            }
        }
        scan = inner_start;
    }
    return std::string::npos;
}

static ParsedAssistantOutput parse_qwen_assistant_output(const std::string& raw,
                                                         const std::vector<ToolDef>& tools = {},
                                                         bool think_started = false) {
    ParsedAssistantOutput out;
    bool eff_think = think_started;
    if (!eff_think) {
        // Infer start-in-reasoning if bare </think> or <channel|> appears before any <think> or <tool_call>
        size_t p_open  = std::min(raw.find("<think>"), raw.find("<|channel>thought"));
        size_t p_tc    = raw.find("<tool_call>");
        size_t p_close = std::min(raw.find("</think>"), raw.find("<channel|>"));
        if (p_close != std::string::npos && p_close < p_open && p_close < p_tc) {
            eff_think = true;
        }
    }

    bool in_think = eff_think;
    std::string rem;
    size_t pos = 0;
    while (pos < raw.size()) {
        if (in_think) {
            size_t p_th = raw.find("</think>", pos);
            size_t p_ch = raw.find("<channel|>", pos);
            size_t best = std::min(p_th, p_ch);
            if (best == std::string::npos) {
                // [v2.7.1] Unclosed <think> recovery: if </think> was omitted before a valid <tool_call>,
                // split reasoning cleanly at the first valid <tool_call> so tool dispatch succeeds.
                size_t p_tc = cf_find_valid_qwen_tool_call(raw, pos, raw.size(), tools);
                if (p_tc != std::string::npos) {
                    out.reasoning.append(raw, pos, p_tc - pos);
                    pos = p_tc;
                    in_think = false;
                    continue;
                }
                out.reasoning.append(raw, pos, raw.size() - pos);
                break;
            }
            out.reasoning.append(raw, pos, best - pos);
            pos = best + ((best == p_th) ? 8 : 10);
            in_think = false;
            continue;
        }
        size_t p_tc = raw.find("<tool_call>", pos);
        size_t p_th = raw.find("<think>", pos);
        size_t p_ch = raw.find("<|channel>thought", pos);
        size_t best = std::min({p_tc, p_th, p_ch});
        if (best == std::string::npos) {
            rem.append(raw, pos, raw.size() - pos);
            break;
        }
        rem.append(raw, pos, best - pos);
        if (best == p_tc) {
            size_t te = raw.find("</tool_call>", best + 11);
            if (te == std::string::npos) {
                // Unclosed <tool_call> at EOF: recover ONLY if inner already contains complete
                // closed <function=...>...</function> (or complete JSON) call(s); otherwise preserve raw text.
                std::string tail = strip_trailing_ctl_tags(raw.substr(best + 11));
                std::vector<ToolCall> batch;
                if (cf_parse_qwen_tool_call_inner_multi(tail, tools, batch)) {
                    for (auto& tc : batch) out.tool_calls.push_back(std::move(tc));
                } else {
                    rem.append(raw, best, raw.size() - best);
                }
                break;
            }
            std::vector<ToolCall> batch;
            if (cf_parse_qwen_tool_call_inner_multi(raw.substr(best + 11, te - (best + 11)), tools, batch)) {
                for (auto& tc : batch) out.tool_calls.push_back(std::move(tc));
            } else {
                // Malformed <tool_call> -> preserve raw text so nothing is silently lost
                rem.append(raw, best, (te + 12) - best);
            }
            pos = te + 12;
        } else {
            pos = best + ((best == p_th) ? 7 : 17);
            in_think = true;
        }
    }
    out.reasoning = trim_ws(strip_trailing_ctl_tags(std::move(out.reasoning)));
    out.content = trim_ws(strip_trailing_ctl_tags(std::move(rem)));
    return out;
}

static inline ParsedAssistantOutput parse_assistant_output(const std::string& raw,
                                                    bool is_muse,
                                                    bool tools_active,
                                                    bool think_started,
                                                    const std::vector<ToolDef>& tools = {},
                                                    const std::string& muse_started_recipient = "") {
    if (!tools_active) {
        SplitReasoning sr = split_reasoning_text(raw, think_started);
        return ParsedAssistantOutput{std::move(sr.reasoning), std::move(sr.content), {}};
    }
    if (is_muse) {
        return parse_muse_assistant_output(raw, tools, muse_started_recipient);
    }
    return parse_qwen_assistant_output(raw, tools, think_started);
}

static inline ParsedAssistantOutput parse_chat_output(const std::string& raw,
                                                      bool is_muse,
                                                      bool tools_active,
                                                      bool think_started,
                                                      const std::vector<ToolDef>& tools = {},
                                                      const std::string& muse_started_recipient = "") {
    return parse_assistant_output(raw, is_muse, tools_active, think_started, tools, muse_started_recipient);
}

// =============================================================================
// Streaming Tool-Aware Parser (Muse Harmony/Atem + Qwen3/Qwen4 <tool_call>)
// =============================================================================

struct StreamDelta {
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

struct ChatStreamParser {
    bool is_muse = false;
    bool tools_active = false;
    std::vector<ToolDef> tools;

    // Non-tool & Qwen / Nemotron reasoning + XML/JSON <tool_call> path
    ReasoningStreamSplitter rsplit;
    bool qwen_in_think = false;
    bool qwen_in_tc = false;
    bool qwen_emitted_content = false;
    std::string qwen_buf;
    std::string qwen_ws_hold;

    // Muse Harmony/Atem state machine
    enum class MuseState { WaitingHeader, InSelf, InContent, InTool, InUnknown, Done };
    MuseState mstate = MuseState::WaitingHeader;
    std::string mbuf;
    bool muse_emitted_content = false;
    bool muse_need_content_sep = false;
    bool muse_emitted_reasoning = false;
    bool muse_need_reasoning_sep = false;
    bool muse_tool_from_content = false;

    ChatStreamParser(bool muse_mode,
                     bool enable_tools,
                     bool think_started,
                     const std::vector<ToolDef>& tool_defs = {},
                     const std::string& muse_started_recip = "")
        : is_muse(muse_mode), tools_active(enable_tools), tools(tool_defs),
          rsplit(think_started), qwen_in_think(think_started) {
        if (is_muse && tools_active) {
            if (muse_started_recip.empty()) {
                mstate = MuseState::WaitingHeader;
            } else {
                std::string lo = cf_to_lower_ascii(muse_started_recip);
                if (lo == "self") mstate = MuseState::InSelf;
                else if (lo == "commentary" || lo == "user" || lo == "final") mstate = MuseState::InContent;
                else mstate = MuseState::InTool;
            }
        }
    }

    static size_t partial_prefix_tail(const std::string& s, const char* const* tags, size_t n_tags) {
        size_t hold = 0;
        for (size_t i = 0; i < n_tags; ++i) {
            const char* tag = tags[i];
            size_t tl = std::strlen(tag);
            size_t max_k = std::min(s.size(), tl - 1);
            for (size_t k = max_k; k >= 1; --k) {
                if (s.compare(s.size() - k, k, tag, k) == 0) {
                    if (k > hold) hold = k;
                    break;
                }
            }
        }
        return hold;
    }

    void emit_muse_content(const std::string& slice, StreamDelta& out) {
        if (slice.empty()) return;
        if (!muse_emitted_content) {
            size_t k = 0;
            while (k < slice.size() && (slice[k] == ' ' || slice[k] == '\n' || slice[k] == '\r' || slice[k] == '\t')) ++k;
            if (k >= slice.size()) return;
            out.content.append(slice, k, slice.size() - k);
            muse_emitted_content = true;
            muse_need_content_sep = false;
        } else {
            if (muse_need_content_sep) {
                size_t k = 0;
                while (k < slice.size() && (slice[k] == ' ' || slice[k] == '\n' || slice[k] == '\r' || slice[k] == '\t')) ++k;
                if (k >= slice.size()) return;
                out.content.push_back('\n');
                out.content.append(slice, k, slice.size() - k);
                muse_need_content_sep = false;
            } else {
                out.content += slice;
            }
        }
    }

    void emit_muse_reasoning(const std::string& slice, StreamDelta& out) {
        if (slice.empty()) return;
        if (muse_need_reasoning_sep && muse_emitted_reasoning) {
            out.reasoning.push_back('\n');
            muse_need_reasoning_sep = false;
        }
        out.reasoning += slice;
        muse_emitted_reasoning = true;
    }

    void step_muse(StreamDelta& out, bool eof) {
        static const char* const kSegStopTags[] = {"<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>assistant"};
        static const char* const kContentTags[] = {"<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>assistant",
                                                   "<atem:function_calls>", "<atem:invoke"};
        while (mstate != MuseState::Done) {
            if (mstate == MuseState::WaitingHeader) {
                // Skip leading whitespace
                size_t ws = 0;
                while (ws < mbuf.size() && (mbuf[ws] == ' ' || mbuf[ws] == '\n' || mbuf[ws] == '\r' || mbuf[ws] == '\t')) ++ws;
                if (ws > 0) mbuf.erase(0, ws);
                if (mbuf.empty()) break;

                // Stop immediately on <|eot|> / <|end_of_text|>
                if (mbuf.rfind("<|eot|>", 0) == 0 || mbuf.rfind("<|end_of_text|>", 0) == 0) {
                    mbuf.clear();
                    mstate = MuseState::Done;
                    break;
                }
                if (mbuf.rfind("<|eom|>", 0) == 0) {
                    mbuf.erase(0, 7);
                    continue;
                }
                // Strip leading "<|start|>\s*assistant"
                size_t p = 0;
                if (mbuf.rfind("<|start|>", 0) == 0) {
                    p = 9;
                    while (p < mbuf.size() && (mbuf[p] == ' ' || mbuf[p] == '\t')) ++p;
                    if (mbuf.compare(p, 9, "assistant") == 0) {
                        p += 9;
                        while (p < mbuf.size() && (mbuf[p] == ' ' || mbuf[p] == '\t')) ++p;
                    } else if (!eof && mbuf.size() - p < 9 && std::string("assistant").compare(0, mbuf.size() - p, mbuf, p, mbuf.size() - p) == 0) {
                        break; // wait for more bytes of "assistant"
                    }
                } else if (!eof && mbuf.size() < 9 && std::string("<|start|>").compare(0, mbuf.size(), mbuf) == 0) {
                    break;
                }

                // Check for segment terminators BEFORE <|message|> so bare headers like
                // "<|start|>assistant to=user<|eot|>" or "to=user<|eom|>" are suppressed cleanly.
                size_t p_eom = mbuf.find("<|eom|>", p);
                size_t p_eot = mbuf.find("<|eot|>", p);
                size_t p_end = mbuf.find("<|end_of_text|>", p);
                size_t p_st  = mbuf.find("<|start|>assistant", p);
                size_t seg_end = std::min({p_eom, p_eot, p_end, p_st});
                size_t msg_pos = mbuf.find("<|message|>", p);
                if (seg_end != std::string::npos && (msg_pos == std::string::npos || seg_end < msg_pos)) {
                    std::string hdr = mbuf.substr(p, seg_end - p);
                    if (trim_ws(hdr).empty() || cf_is_bare_muse_header(hdr, p > 0)) {
                        if (seg_end == p_eom) { mbuf.erase(0, seg_end + 7); continue; }
                        if (seg_end == p_st)  { mbuf.erase(0, seg_end); continue; }
                        mbuf.clear();
                        mstate = MuseState::Done;
                        break;
                    }
                    if (p > 0) mbuf.erase(0, p);
                    mstate = MuseState::InContent;
                    continue;
                }
                if (msg_pos != std::string::npos) {
                    std::string hdr = trim_ws(mbuf.substr(p, msg_pos - p));
                    mbuf.erase(0, msg_pos + 11);
                    std::string recip;
                    if (hdr.rfind("to=", 0) == 0) {
                        size_t re = 3;
                        while (re < hdr.size() && !std::isspace((unsigned char)hdr[re]) && hdr[re] != '<') ++re;
                        recip = hdr.substr(3, re - 3);
                    }
                    std::string rlow = cf_to_lower_ascii(recip);
                    if (rlow == "self") {
                        mstate = MuseState::InSelf;
                        if (muse_emitted_reasoning) muse_need_reasoning_sep = true;
                    } else if (rlow == "commentary" || rlow == "user" || rlow == "final") {
                        mstate = MuseState::InContent;
                        if (muse_emitted_content) muse_need_content_sep = true;
                    } else if (rlow.empty()) {
                        mstate = MuseState::InUnknown;
                    } else {
                        mstate = MuseState::InTool;
                    }
                    continue;
                }

                // If we already see <atem:function_calls> without header (forced/malformed), switch to InTool
                if (mbuf.find("<atem:function_calls>") != std::string::npos || mbuf.find("<atem:invoke") != std::string::npos) {
                    if (p > 0) mbuf.erase(0, p);
                    mstate = MuseState::InTool;
                    continue;
                }
                if (!eof && mbuf.size() <= 96) break; // wait for <|message|> or terminator
                // On EOF or excessively long non-header text: suppress bare header directives (e.g. "to=user", "<|start|>assistant")
                if (eof) {
                    std::string tail = mbuf.substr(p);
                    if (trim_ws(tail).empty() || cf_is_bare_muse_header(tail, p > 0)) {
                        mbuf.clear();
                        mstate = MuseState::Done;
                        break;
                    }
                }
                if (p > 0) mbuf.erase(0, p);
                mstate = MuseState::InContent;
                continue;
            }

            if (mstate == MuseState::InSelf) {
                size_t p_eom = mbuf.find("<|eom|>");
                size_t p_eot = mbuf.find("<|eot|>");
                size_t p_end = mbuf.find("<|end_of_text|>");
                size_t p_st  = mbuf.find("<|start|>assistant");
                size_t best = std::min({p_eom, p_eot, p_end, p_st});
                if (best != std::string::npos) {
                    emit_muse_reasoning(mbuf.substr(0, best), out);
                    if (best == p_eom) { mbuf.erase(0, best + 7); mstate = MuseState::WaitingHeader; }
                    else if (best == p_st) { mbuf.erase(0, best); mstate = MuseState::WaitingHeader; }
                    else { mbuf.clear(); mstate = MuseState::Done; }
                    continue;
                }
                if (eof) {
                    emit_muse_reasoning(strip_trailing_ctl_tags(std::move(mbuf)), out);
                    mbuf.clear();
                    mstate = MuseState::Done;
                    break;
                }
                size_t hold = partial_prefix_tail(mbuf, kSegStopTags, 4);
                if (mbuf.size() > hold) {
                    emit_muse_reasoning(mbuf.substr(0, mbuf.size() - hold), out);
                    mbuf.erase(0, mbuf.size() - hold);
                }
                break;
            }

            if (mstate == MuseState::InContent) {
                size_t p_eom = mbuf.find("<|eom|>");
                size_t p_eot = mbuf.find("<|eot|>");
                size_t p_end = mbuf.find("<|end_of_text|>");
                size_t p_st  = mbuf.find("<|start|>assistant");
                size_t p_af  = mbuf.find("<atem:function_calls>");
                size_t p_ai  = mbuf.find("<atem:invoke");
                size_t best = std::min({p_eom, p_eot, p_end, p_st, p_af, p_ai});
                if (best != std::string::npos) {
                    emit_muse_content(mbuf.substr(0, best), out);
                    if (best == p_af || best == p_ai) {
                        mbuf.erase(0, best);
                        mstate = MuseState::InTool;
                        muse_tool_from_content = true;
                    } else if (best == p_eom) {
                        mbuf.erase(0, best + 7);
                        mstate = MuseState::WaitingHeader;
                    } else if (best == p_st) {
                        mbuf.erase(0, best);
                        mstate = MuseState::WaitingHeader;
                    } else {
                        mbuf.clear();
                        mstate = MuseState::Done;
                    }
                    continue;
                }
                if (eof) {
                    emit_muse_content(strip_trailing_ctl_tags(std::move(mbuf)), out);
                    mbuf.clear();
                    mstate = MuseState::Done;
                    break;
                }
                size_t hold = partial_prefix_tail(mbuf, kContentTags, 6);
                if (mbuf.size() > hold) {
                    emit_muse_content(mbuf.substr(0, mbuf.size() - hold), out);
                    mbuf.erase(0, mbuf.size() - hold);
                }
                break;
            }

            if (mstate == MuseState::InTool || mstate == MuseState::InUnknown) {
                bool allow_text_fallback = (mstate == MuseState::InUnknown || muse_tool_from_content);
                size_t p_eom = mbuf.find("<|eom|>");
                size_t p_eot = mbuf.find("<|eot|>");
                size_t p_end = mbuf.find("<|end_of_text|>");
                size_t p_st  = mbuf.find("<|start|>assistant");
                size_t seg_end = std::min({p_eom, p_eot, p_end, p_st});

                // Emit completed <atem:function_calls>...</atem:function_calls> immediately without waiting for next segment!
                size_t p_af_end = mbuf.find("</atem:function_calls>");
                if (p_af_end != std::string::npos && (seg_end == std::string::npos || p_af_end < seg_end)) {
                    std::string span = mbuf.substr(0, p_af_end + 22);
                    mbuf.erase(0, p_af_end + 22);
                    std::string rem;
                    size_t got = parse_atem_blocks(span, tools, out.tool_calls, rem);
                    if (allow_text_fallback && got == 0) emit_muse_content(rem, out);
                    if (muse_tool_from_content) {
                        muse_tool_from_content = false;
                        mstate = MuseState::InContent;
                    }
                    continue;
                }

                if (seg_end != std::string::npos) {
                    std::string span = mbuf.substr(0, seg_end);
                    std::string rem;
                    size_t got = parse_atem_blocks(span, tools, out.tool_calls, rem);
                    if (allow_text_fallback && got == 0) emit_muse_content(rem, out);
                    muse_tool_from_content = false;
                    if (seg_end == p_eom) { mbuf.erase(0, seg_end + 7); mstate = MuseState::WaitingHeader; }
                    else if (seg_end == p_st) { mbuf.erase(0, seg_end); mstate = MuseState::WaitingHeader; }
                    else { mbuf.clear(); mstate = MuseState::Done; }
                    continue;
                }

                if (eof) {
                    std::string span = strip_trailing_ctl_tags(std::move(mbuf));
                    mbuf.clear();
                    std::string rem;
                    size_t got = parse_atem_blocks(span, tools, out.tool_calls, rem);
                    if (allow_text_fallback && got == 0) emit_muse_content(rem, out);
                    muse_tool_from_content = false;
                    mstate = MuseState::Done;
                    break;
                }
                break;
            }
        }
    }

    void emit_qwen_text(const std::string& piece, StreamDelta& out) {
        if (piece.empty()) return;
        size_t non_ws = 0;
        while (non_ws < piece.size() && (piece[non_ws] == ' ' || piece[non_ws] == '\n' || piece[non_ws] == '\r' || piece[non_ws] == '\t')) ++non_ws;
        if (non_ws == piece.size()) {
            qwen_ws_hold += piece;
            return;
        }
        size_t trail = piece.size();
        while (trail > non_ws && (piece[trail - 1] == ' ' || piece[trail - 1] == '\n' || piece[trail - 1] == '\r' || piece[trail - 1] == '\t')) --trail;
        if (qwen_emitted_content) {
            out.content += qwen_ws_hold;
            out.content.append(piece, 0, trail);
        } else {
            out.content.append(piece, non_ws, trail - non_ws);
            qwen_emitted_content = true;
        }
        qwen_ws_hold.assign(piece, trail, piece.size() - trail);
    }

    void step_qwen_stream(const std::string& chunk, StreamDelta& out, bool eof) {
        static const char* const kThinkCloseTags[] = {
            "</think>", "<channel|>", "<tool_call>", "<|im_end|>", "<|eot|>", "<|end_of_text|>", "<turn|>"
        };
        static const char* const kVisOpenTags[] = {
            "<tool_call>", "<think>", "<|channel>thought", "<|im_end|>", "<|eot|>", "<|end_of_text|>", "<turn|>"
        };
        static const char* const kCtlTags[] = { "<|im_end|>", "<|eot|>", "<|end_of_text|>", "<turn|>" };
        auto find_earliest_ctl = [&](size_t& out_len) -> size_t {
            size_t best = std::string::npos;
            out_len = 0;
            for (const char* t : kCtlTags) {
                size_t p = qwen_buf.find(t);
                if (p != std::string::npos && p < best) {
                    best = p;
                    out_len = std::strlen(t);
                }
            }
            return best;
        };
        qwen_buf += chunk;
        while (!qwen_buf.empty()) {
            if (qwen_in_think) {
                size_t p_th = qwen_buf.find("</think>");
                size_t p_ch = qwen_buf.find("<channel|>");
                size_t ctl_len = 0;
                size_t p_ctl = find_earliest_ctl(ctl_len);
                size_t best = std::min({p_th, p_ch, p_ctl});
                if (best != std::string::npos) {
                    if (best == p_th || best == p_ch) {
                        if (best > 0) out.reasoning.append(qwen_buf, 0, best);
                        qwen_buf.erase(0, best + ((best == p_th) ? 8 : 10));
                        qwen_in_think = false;
                        continue;
                    }
                    // [v2.7.1] Control/stop tag reached inside unclosed <think>: recover valid <tool_call>
                    size_t p_tc = cf_find_valid_qwen_tool_call(qwen_buf, 0, best, tools);
                    if (p_tc != std::string::npos) {
                        if (p_tc > 0) out.reasoning.append(qwen_buf, 0, p_tc);
                        qwen_buf.erase(0, p_tc);
                        qwen_in_think = false;
                        continue;
                    }
                    if (best > 0) out.reasoning.append(qwen_buf, 0, best);
                    qwen_buf.erase(0, best + ctl_len);
                    continue;
                }
                if (eof) {
                    size_t p_tc = cf_find_valid_qwen_tool_call(qwen_buf, 0, qwen_buf.size(), tools);
                    if (p_tc != std::string::npos) {
                        if (p_tc > 0) out.reasoning.append(qwen_buf, 0, p_tc);
                        qwen_buf.erase(0, p_tc);
                        qwen_in_think = false;
                        continue;
                    }
                    out.reasoning += strip_trailing_ctl_tags(std::move(qwen_buf));
                    qwen_buf.clear();
                    break;
                }
                // Hold from the first "<tool_call>" inside unclosed <think> until </think>, stop tag, or EOF
                size_t p_tc_hold = qwen_buf.find("<tool_call>");
                if (p_tc_hold != std::string::npos) {
                    if (p_tc_hold > 0) {
                        out.reasoning.append(qwen_buf, 0, p_tc_hold);
                        qwen_buf.erase(0, p_tc_hold);
                    }
                    if (qwen_buf.size() > 32768) {
                        size_t next_tc = qwen_buf.find("<tool_call>", 11);
                        size_t flush_n = (next_tc != std::string::npos) ? next_tc : 11;
                        out.reasoning.append(qwen_buf, 0, flush_n);
                        qwen_buf.erase(0, flush_n);
                        continue;
                    }
                    break;
                }
                size_t hold = partial_prefix_tail(qwen_buf, kThinkCloseTags, 7);
                if (qwen_buf.size() > hold) {
                    out.reasoning.append(qwen_buf, 0, qwen_buf.size() - hold);
                    qwen_buf.erase(0, qwen_buf.size() - hold);
                }
                break;
            } else if (qwen_in_tc) {
                size_t te = qwen_buf.find("</tool_call>");
                if (te != std::string::npos) {
                    std::string inner = qwen_buf.substr(0, te);
                    qwen_buf.erase(0, te + 12);
                    qwen_in_tc = false;
                    std::vector<ToolCall> batch;
                    if (cf_parse_qwen_tool_call_inner_multi(inner, tools, batch)) {
                        qwen_ws_hold.clear(); // drop separator whitespace around valid <tool_call>
                        for (auto& tc : batch) out.tool_calls.push_back(std::move(tc));
                    } else {
                        emit_qwen_text("<tool_call>" + inner + "</tool_call>", out);
                    }
                    continue;
                }
                if (eof) {
                    // Unclosed <tool_call> at EOF: recover ONLY if inner already contains complete
                    // closed <function=...>...</function> (or complete JSON) call(s); otherwise flush raw text.
                    std::string tail = strip_trailing_ctl_tags(std::move(qwen_buf));
                    qwen_buf.clear();
                    qwen_in_tc = false;
                    std::vector<ToolCall> batch;
                    if (cf_parse_qwen_tool_call_inner_multi(tail, tools, batch)) {
                        qwen_ws_hold.clear();
                        for (auto& tc : batch) out.tool_calls.push_back(std::move(tc));
                    } else {
                        emit_qwen_text("<tool_call>" + tail, out);
                    }
                    break;
                }
                break;
            } else {
                size_t p_tc = qwen_buf.find("<tool_call>");
                size_t p_th = qwen_buf.find("<think>");
                size_t p_ch = qwen_buf.find("<|channel>thought");
                size_t ctl_len = 0;
                size_t p_ctl = find_earliest_ctl(ctl_len);
                size_t best = std::min({p_tc, p_th, p_ch, p_ctl});
                if (best != std::string::npos) {
                    if (best > 0) emit_qwen_text(qwen_buf.substr(0, best), out);
                    if (best == p_tc) {
                        qwen_buf.erase(0, best + 11);
                        qwen_in_tc = true;
                    } else if (best == p_th || best == p_ch) {
                        qwen_buf.erase(0, best + ((best == p_th) ? 7 : 17));
                        qwen_in_think = true;
                    } else {
                        qwen_buf.erase(0, best + ctl_len);
                    }
                    continue;
                }
                if (eof) {
                    emit_qwen_text(strip_trailing_ctl_tags(std::move(qwen_buf)), out);
                    qwen_buf.clear();
                    break;
                }
                size_t hold = partial_prefix_tail(qwen_buf, kVisOpenTags, 7);
                if (qwen_buf.size() > hold) {
                    emit_qwen_text(qwen_buf.substr(0, qwen_buf.size() - hold), out);
                    qwen_buf.erase(0, qwen_buf.size() - hold);
                }
                break;
            }
        }
        if (eof) qwen_ws_hold.clear();
    }

    StreamDelta push(const std::string& chunk) {
        StreamDelta out;
        if (chunk.empty()) return out;
        if (!tools_active) {
            SplitReasoning sr = rsplit.push(chunk);
            out.reasoning = std::move(sr.reasoning);
            out.content = std::move(sr.content);
            return out;
        }
        if (is_muse) {
            mbuf += chunk;
            step_muse(out, false);
            return out;
        }
        step_qwen_stream(chunk, out, false);
        return out;
    }

    StreamDelta finish() {
        StreamDelta out;
        if (!tools_active) {
            SplitReasoning sr = rsplit.finish();
            out.reasoning = std::move(sr.reasoning);
            out.content = std::move(sr.content);
            return out;
        }
        if (is_muse) {
            step_muse(out, true);
            return out;
        }
        step_qwen_stream("", out, true);
        return out;
    }
};

// =============================================================================
// OpenAI JSON & SSE Serialization Helpers for Tool Calls
// =============================================================================

static std::string format_tool_calls_json_array(const std::vector<ToolCall>& calls) {
    std::string s = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) s.push_back(',');
        s += "{\"id\":\"" + json_escape(calls[i].id) +
             "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(calls[i].name) +
             "\",\"arguments\":\"" + json_escape(calls[i].arguments) + "\"}}";
    }
    s.push_back(']');
    return s;
}

static std::string format_oai_assistant_message_json(const ParsedAssistantOutput& out) {
    std::string msg = "{\"role\":\"assistant\",";
    if (out.has_tool_calls() && out.content.empty()) {
        msg += "\"content\":null";
    } else {
        msg += "\"content\":\"" + json_escape(out.content) + "\"";
    }
    if (!out.reasoning.empty()) {
        msg += ",\"reasoning_content\":\"" + json_escape(out.reasoning) + "\"";
    }
    if (out.has_tool_calls()) {
        msg += ",\"tool_calls\":" + format_tool_calls_json_array(out.tool_calls);
    }
    msg.push_back('}');
    return msg;
}

// Splits a UTF-8 string into chunks of at most `max_bytes` bytes without splitting multi-byte codepoints.
static std::vector<std::string> cf_split_utf8_chunks(const std::string& s, size_t max_bytes = 64) {
    std::vector<std::string> chunks;
    if (s.empty()) return chunks;
    size_t i = 0;
    while (i < s.size()) {
        size_t end = std::min(s.size(), i + max_bytes);
        if (end < s.size()) {
            while (end > i && ((unsigned char)s[end] & 0xC0u) == 0x80u) --end;
            if (end == i) end = std::min(s.size(), i + max_bytes);
        }
        chunks.push_back(s.substr(i, end - i));
        i = end;
    }
    return chunks;
}

// Formats OpenAI SSE delta.tool_calls events for a single ToolCall:
//   1. Header chunk with index, id, type:"function", function:{name, arguments:""}
//   2. Arguments chunk(s) with index, function:{arguments:"..."}
static std::vector<std::string> format_oai_sse_tool_call_events(const std::string& resp_model,
                                                                const ToolCall& tc,
                                                                int tc_index,
                                                                bool include_role,
                                                                const std::string& tail_suffix) {
    std::vector<std::string> evs;
    std::string hdr_delta = "{";
    if (include_role) hdr_delta += "\"role\":\"assistant\",";
    hdr_delta += "\"tool_calls\":[{\"index\":" + std::to_string(tc_index) +
                 ",\"id\":\"" + json_escape(tc.id) +
                 "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tc.name) +
                 "\",\"arguments\":\"\"}}]}";
    evs.push_back("data: {\"id\":\"chatcmpl-blackadder\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                  json_escape(resp_model) + "\",\"choices\":[{\"index\":0,\"delta\":" + hdr_delta + tail_suffix);

    auto arg_chunks = cf_split_utf8_chunks(tc.arguments, 64);
    for (const auto& ac : arg_chunks) {
        std::string ad = "{\"tool_calls\":[{\"index\":" + std::to_string(tc_index) +
                         ",\"function\":{\"arguments\":\"" + json_escape(ac) + "\"}}]}";
        evs.push_back("data: {\"id\":\"chatcmpl-blackadder\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                      json_escape(resp_model) + "\",\"choices\":[{\"index\":0,\"delta\":" + ad + tail_suffix);
    }
    return evs;
}

} // namespace orochi
