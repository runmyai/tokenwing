#include "server-task.h"

#include "build-info.h"
#include "server-chat.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "server-common.h"

#include <sstream>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <random>
#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>   // OpenProcess
#include <process.h>   // _getpid
#endif

//
// task_params
//

json task_params::format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const {
    json data = json::array();
    for (const auto & lb : logit_bias) {
        data.push_back(json{
            {"bias", lb.bias},
            {"token", lb.token},
        });
    }
    return data;
}

json task_params::to_json(bool only_metrics) const {
    std::vector<std::string> samplers;
    samplers.reserve(sampling.samplers.size());
    for (const auto & sampler : sampling.samplers) {
        samplers.emplace_back(common_sampler_type_to_str(sampler));
    }

    json lora = json::array();
    for (auto & it : this->lora) {
        lora.push_back({{"id", it.first}, {"scale", it.second}});
    }

    if (only_metrics) {
        return json {
            {"seed",                      sampling.seed},
            {"temperature",               sampling.temp},
            {"dynatemp_range",            sampling.dynatemp_range},
            {"dynatemp_exponent",         sampling.dynatemp_exponent},
            {"top_k",                     sampling.top_k},
            {"top_p",                     sampling.top_p},
            {"min_p",                     sampling.min_p},
            {"top_n_sigma",               sampling.top_n_sigma},
            {"xtc_probability",           sampling.xtc_probability},
            {"xtc_threshold",             sampling.xtc_threshold},
            {"typical_p",                 sampling.typ_p},
            {"repeat_last_n",             sampling.penalty_last_n},
            {"repeat_penalty",            sampling.penalty_repeat},
            {"presence_penalty",          sampling.penalty_present},
            {"frequency_penalty",         sampling.penalty_freq},
            {"dry_multiplier",            sampling.dry_multiplier},
            {"dry_base",                  sampling.dry_base},
            {"dry_allowed_length",        sampling.dry_allowed_length},
            {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
            {"mirostat",                  sampling.mirostat},
            {"mirostat_tau",              sampling.mirostat_tau},
            {"mirostat_eta",              sampling.mirostat_eta},
            {"adaptive_target",           sampling.adaptive_target},
            {"adaptive_decay",            sampling.adaptive_decay},
            {"max_tokens",                n_predict},
            {"n_predict",                 n_predict}, // TODO: deduplicate?
            {"n_keep",                    n_keep},
            {"n_discard",                 n_discard},
            {"ignore_eos",                sampling.ignore_eos},
            {"stream",                    stream},
            {"n_probs",                   sampling.n_probs},
            {"min_keep",                  sampling.min_keep},
            {"chat_format",               common_chat_format_name(chat_format)},
            {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
            {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
            {"generation_prompt",         sampling.generation_prompt},
            {"samplers",                  samplers},
            {"speculative.types",         common_speculative_type_name_str(speculative.types)},
            {"timings_per_token",         timings_per_token},
            {"post_sampling_probs",       post_sampling_probs},
            {"backend_sampling",          sampling.backend_sampling},
            {"lora",                      lora},
        };
    }

    auto grammar_triggers = json::array();
    for (const auto & trigger : sampling.grammar_triggers) {
        server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.to_json());
    }

    return json {
        {"seed",                      sampling.seed},
        {"temperature",               sampling.temp},
        {"dynatemp_range",            sampling.dynatemp_range},
        {"dynatemp_exponent",         sampling.dynatemp_exponent},
        {"top_k",                     sampling.top_k},
        {"top_p",                     sampling.top_p},
        {"min_p",                     sampling.min_p},
        {"top_n_sigma",               sampling.top_n_sigma},
        {"xtc_probability",           sampling.xtc_probability},
        {"xtc_threshold",             sampling.xtc_threshold},
        {"typical_p",                 sampling.typ_p},
        {"repeat_last_n",             sampling.penalty_last_n},
        {"repeat_penalty",            sampling.penalty_repeat},
        {"presence_penalty",          sampling.penalty_present},
        {"frequency_penalty",         sampling.penalty_freq},
        {"dry_multiplier",            sampling.dry_multiplier},
        {"dry_base",                  sampling.dry_base},
        {"dry_allowed_length",        sampling.dry_allowed_length},
        {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
        {"dry_sequence_breakers",     sampling.dry_sequence_breakers},
        {"mirostat",                  sampling.mirostat},
        {"mirostat_tau",              sampling.mirostat_tau},
        {"mirostat_eta",              sampling.mirostat_eta},
        {"adaptive_target",           sampling.adaptive_target},
        {"adaptive_decay",            sampling.adaptive_decay},
        {"stop",                      antiprompt},
        {"max_tokens",                n_predict},
        {"n_predict",                 n_predict}, // TODO: deduplicate?
        {"n_keep",                    n_keep},
        {"n_discard",                 n_discard},
        {"ignore_eos",                sampling.ignore_eos},
        {"stream",                    stream},
        {"logit_bias",                format_logit_bias(sampling.logit_bias)},
        {"n_probs",                   sampling.n_probs},
        {"min_keep",                  sampling.min_keep},
        {"grammar",                   common_grammar_value(sampling.grammar)},
        {"grammar_lazy",              sampling.grammar_lazy},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          sampling.preserved_tokens},
        {"chat_format",               common_chat_format_name(chat_format)},
        {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
        {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
        {"generation_prompt",         sampling.generation_prompt},
        {"samplers",                  samplers},
        {"speculative.types",         common_speculative_type_name_str(speculative.types)},
        {"timings_per_token",         timings_per_token},
        {"post_sampling_probs",       post_sampling_probs},
        {"backend_sampling",          sampling.backend_sampling},
        {"lora",                      lora},
    };
}

//
// task_result_state
//
task_result_state::task_result_state(common_chat_session session)
    : chat_session(std::move(session))
    , chat_msg(chat_session.msg())
    , oai_resp_id("resp_" + random_string())
    , oai_resp_reasoning_id("rs_" + random_string())
    , oai_resp_message_id("msg_" + random_string()) {
}

common_chat_msg task_result_state::update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls) {
    auto msg_prv_copy = chat_msg;
    auto new_msg = is_partial ? chat_session.feed(added) : chat_session.finish(added);
    if (!new_msg.empty()) {
        new_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        chat_msg = new_msg;
        auto all_diffs = common_chat_msg_diff::compute_diffs(msg_prv_copy, chat_msg);

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id   = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}

//
// result_prompt_progress
//
json result_prompt_progress::to_json() const {
    return json {
        {"total",     total},
        {"cache",     cache},
        {"processed", processed},
        {"time_ms",   time_ms},
    };
}

static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
        case STOP_TYPE_EOS:   return "eos";
        case STOP_TYPE_WORD:  return "word";
        case STOP_TYPE_LIMIT: return "limit";
        default:              return "none";
    }
}

//
// completion_token_output
//

json completion_token_output::to_json(bool post_sampling_probs) const {
    json probs_for_token = json::array();
    for (const auto & p : probs) {
        std::string txt(p.txt);
        txt.resize(validate_utf8(txt));
        probs_for_token.push_back(json {
            {"id",      p.tok},
            {"token",   txt},
            {"bytes",   str_to_bytes(p.txt)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
        });
    }
    return probs_for_token;
}

json completion_token_output::probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs) {
    json out = json::array();
    for (const auto & p : probs) {
        std::string txt(p.text_to_send);
        txt.resize(validate_utf8(txt));
        out.push_back(json {
            {"id",           p.tok},
            {"token",        txt},
            {"bytes",        str_to_bytes(p.text_to_send)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
            {
                post_sampling_probs ? "top_probs" : "top_logprobs",
                p.to_json(post_sampling_probs)
            },
        });
    }
    return out;
}

float completion_token_output::logarithm(float x) {
    // the JSON library converts -inf to null, so we need to prevent that
    return x == 0.0f ? std::numeric_limits<float>::lowest() : std::log(x);
}

std::vector<unsigned char> completion_token_output::str_to_bytes(const std::string & str) {
    std::vector<unsigned char> bytes;
    for (unsigned char c : str) {
        bytes.push_back(c);
    }
    return bytes;
}

//
// server_task_result_cmpl_final
//
json server_task_result_cmpl_final::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return stream ? to_json_oaicompat_chat_stream() : to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return stream ? to_json_oaicompat_resp_stream() : to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return stream ? to_json_anthropic_stream() : to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_final::to_json_non_oaicompat() {
    json res = json {
        {"index",               index},
        {"content",             content.text},
        {"tokens",              tokens},
        {"id_slot",             id_slot},
        {"stop",                true},
        {"model",               oaicompat_model},
        {"tokens_predicted",    n_decoded},
        {"tokens_evaluated",    n_prompt_tokens},
        {"generation_settings", generation_params.to_json()},
        {"prompt",              prompt},
        {"has_new_line",        has_new_line},
        {"truncated",           truncated},
        {"stop_type",           stop_type_to_str(stop)},
        {"stopping_word",       stopping_word},
        {"tokens_cached",       n_tokens_cached},
        {"timings",             stats.to_json()},
    };
    if (!stream && !probs_output.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs);
    }
    return response_fields.empty() ? res : json_get_nested_values(response_fields, res);
}

json server_task_result_cmpl_final::usage_json_oaicompat() {
    return json {
        {"completion_tokens", n_decoded},
        {"prompt_tokens",     n_prompt_tokens},
        {"total_tokens",      n_decoded + n_prompt_tokens},
        {"prompt_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
    };
}

json server_task_result_cmpl_final::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (!stream && probs_output.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }
    json finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = "stop";
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", finish_reason},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json choice {
        {"finish_reason", finish_reason},
        {"index", index},
        {"message", msg.to_json_oaicompat()},
    };

    if (!stream && probs_output.size() > 0) {
        choice["logprobs"] = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }

    std::time_t t = std::time(0);

    json res = json {
        {"choices",            json::array({choice})},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat_stream() {
    std::time_t t = std::time(0);
    std::string finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json deltas = json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", server_chat_msg_diff_to_json_oaicompat(diff)},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    }

    deltas.push_back({
        {"choices", json::array({
            json {
                {"finish_reason", finish_reason},
                {"index", index},
                {"delta", json::object()},
            },
        })},
        {"created",            t},
        {"id",                 oaicompat_cmpl_id},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion.chunk"},
    });

    if (include_usage) {
        // OpenAI API spec for chat.completion.chunks specifies an empty `choices` array for the last chunk when including usage
        // https://platform.openai.com/docs/api-reference/chat_streaming/streaming#chat_streaming/streaming-choices
        deltas.push_back({
            {"choices", json::array()},
            {"created",            t},
            {"id",                 oaicompat_cmpl_id},
            {"model",              oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object",             "chat.completion.chunk"},
            {"usage",              usage_json_oaicompat()},
        });
    }

    if (stats.is_set()) {
        deltas.back()["timings"] = stats.to_json();
    }

    // extra fields for debugging purposes
    if (verbose && !deltas.empty()) {
        deltas.front()["__verbose"] = to_json_non_oaicompat();
    }

    return deltas;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp() {
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    std::vector<json> output;

    if (msg.reasoning_content != "") {
        output.push_back(json {
            {"id",      "rs_" + random_string()},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            "completed"},
        });
    }

    if (msg.content != "") {
        output.push_back(json {
            {"content", json::array({ json {
                {"type",        "output_text"},
                {"annotations", json::array()},
                {"logprobs",    json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + random_string()},
            {"role",   msg.role},
            {"status", "completed"},
            {"type",   "message"},
        });
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        output.push_back(json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    json res = {
        {"completed_at", t},
        {"created_at",   t},
        {"id",           oai_resp_id},
        {"model",        oaicompat_model},
        {"object",       "response"},
        {"output",       output},
        {"status",       "completed"},
        {"usage",        json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp_stream() {
    std::vector<json> server_sent_events;
    std::vector<json> output;
    size_t output_index = 0;

    if (oaicompat_msg.reasoning_content != "") {
        const size_t item_output_index = output_index++;
        const json output_item = json {
            {"id",      oai_resp_reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        const size_t item_output_index = output_index++;
        server_sent_events.push_back(json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"text",    oaicompat_msg.content}
            }}
        });

        const json content_part = {
            {"type",        "output_text"},
            {"annotations", json::array()},
            {"logprobs",    json::array()},
            {"text",        oaicompat_msg.content}
        };

        server_sent_events.push_back(json {
            {"event", "response.content_part.done"},
            {"data", json {
                {"type",    "response.content_part.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"part",    content_part}
            }}
        });
        const json output_item = {
            {"type",    "message"},
            {"status",  "completed"},
            {"id",      oai_resp_message_id},
            {"content", json::array({content_part})},
            {"role",    "assistant"}
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        const size_t item_output_index = output_index++;
        const json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    server_sent_events.push_back(json {
        {"event", "response.completed"},
        {"data", json {
            {"type", "response.completed"},
            {"response", json {
                {"id",         oai_resp_id},
                {"object",     "response"},
                {"created_at", t},
                {"status",     "completed"},
                {"model",      oaicompat_model},
                {"output",     output},
                {"usage",      json {
                    {"input_tokens",  n_prompt_tokens},
                    {"output_tokens", n_decoded},
                    {"total_tokens",  n_decoded + n_prompt_tokens},
                    {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
                }}
            }},
        }}
    });

    if (stats.is_set()) {
        server_sent_events.back().at("data")["timings"] = stats.to_json();
    }

    return server_sent_events;
}

json server_task_result_cmpl_final::to_json_oaicompat_asr() {
    json event = json {
        {"type",  "transcript.text.done"},
        {"text",  oaicompat_msg.content},
        {"usage", json {
            {"type",         "tokens"},
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };
    return event;
}

json server_task_result_cmpl_final::to_json_anthropic() {
    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    json content_blocks = json::array();

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    // thinking block comes first (Anthropic extended thinking format)
    if (!msg.reasoning_content.empty()) {
        content_blocks.push_back({
            {"type", "thinking"},
            {"thinking", msg.reasoning_content},
            {"signature", ""}  // empty signature for local models (no cryptographic verification)
        });
    }

    if (!msg.content.empty()) {
        content_blocks.push_back({
            {"type", "text"},
            {"text", msg.content}
        });
    }

    for (const auto & tool_call : msg.tool_calls) {
        json tool_use_block = {
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name}
        };

        try {
            tool_use_block["input"] = json::parse(tool_call.arguments);
        } catch (const std::exception &) {
            tool_use_block["input"] = json::object();
        }

        content_blocks.push_back(tool_use_block);
    }

    json res = {
        {"id", oaicompat_cmpl_id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", content_blocks},
        {"model", oaicompat_model},
        {"stop_reason", stop_reason},
        {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)},
        {"usage", {
            {"cache_read_input_tokens", n_prompt_tokens_cache},
            {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
            {"output_tokens", n_decoded}
        }}
    };

    return res;
}

json server_task_result_cmpl_final::to_json_anthropic_stream() {
    json events = json::array();

    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    bool has_thinking = !oaicompat_msg.reasoning_content.empty();
    bool has_text     = !oaicompat_msg.content.empty();
    size_t num_tool_calls = oaicompat_msg.tool_calls.size();

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    size_t text_block_index     = has_thinking ? 1 : 0;

    bool thinking_block_started = false;
    bool text_block_started     = false;
    std::unordered_set<size_t> tool_calls_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + diff.tool_call_index;

            if (tool_calls_started.find(diff.tool_call_index) == tool_calls_started.end()) {
                const auto & full_tool_call = oaicompat_msg.tool_calls[diff.tool_call_index];

                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", full_tool_call.id},
                            {"name", full_tool_call.name}
                        }}
                    }}
                });
                tool_calls_started.insert(diff.tool_call_index);
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    // close content blocks in order
    if (has_thinking) {
        // Anthropic API requires a signature_delta before closing thinking blocks
        // We use an empty signature since we can't generate a cryptographic signature for local models
        events.push_back({
            {"event", "content_block_delta"},
            {"data", {
                {"type", "content_block_delta"},
                {"index", thinking_block_index},
                {"delta", {
                    {"type", "signature_delta"},
                    {"signature", ""}
                }}
            }}
        });
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", thinking_block_index}
            }}
        });
    }

    if (has_text) {
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", text_block_index}
            }}
        });
    }

    for (size_t i = 0; i < num_tool_calls; i++) {
        size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + i;
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", content_block_index}
            }}
        });
    }

    events.push_back({
        {"event", "message_delta"},
        {"data", {
            {"type", "message_delta"},
            {"delta", {
                {"stop_reason", stop_reason},
                {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)}
            }},
            {"usage", {
                {"output_tokens", n_decoded}
            }}
        }}
    });

    events.push_back({
        {"event", "message_stop"},
        {"data", {
            {"type", "message_stop"}
        }}
    });

    return events;
}

//
// server_task_result_cmpl_partial
//
void server_task_result_cmpl_partial::update(task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;

    oai_resp_created       = state.oai_resp_created;
    oai_resp_id            = state.oai_resp_id;
    oai_resp_reasoning_id  = state.oai_resp_reasoning_id;
    oai_resp_message_id    = state.oai_resp_message_id;
    oai_resp_fc_id         = state.oai_resp_fc_id;

    // track if the accumulated message has any reasoning content
    anthropic_has_reasoning = !state.chat_msg.reasoning_content.empty();

    if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && !state.oai_resp_created && (is_progress || n_decoded == 1)) {
        state.oai_resp_created = true;
    }

    // Pre-compute state updates based on diffs (for next chunk)
    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty() && !state.thinking_block_started) {
            state.thinking_block_started = true;
        }
        if (!diff.content_delta.empty() && !state.text_block_started) {
            state.text_block_started = true;
        }
        if (!diff.tool_call_delta.name.empty()) {
            state.oai_resp_fc_id = diff.tool_call_delta.id;
        }
    }
}

json server_task_result_cmpl_partial::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    if (is_begin) {
        return nullptr; // simply signal to HTTP handler to send the headers and status code
    }
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_partial::to_json_non_oaicompat() {
    // non-OAI-compat JSON
    json res = json {
        {"index",            index},
        {"content",          content.text},
        {"tokens",           tokens},
        {"stop",             false},
        {"id_slot",          id_slot},
        {"tokens_predicted", n_decoded},
        {"tokens_evaluated", n_prompt_tokens},
    };
    // populate the timings object when needed (usually for the last response or with timings_per_token enabled)
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }
    if (!prob_output.probs.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs);
    }
    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (prob_output.probs.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
        };
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", nullptr},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"id",                 oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }

    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat_chat() {
    bool first = n_decoded == 1;
    std::time_t t = std::time(0);
    json choices;

    std::vector<json> deltas;
    auto add_delta = [&](const json & delta) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", delta},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    };
    // We have to send an initial update to conform to openai behavior
    if (first || is_progress) {
        add_delta({
            {"role", "assistant"},
            {"content", nullptr},
        });
    }

    for (const auto & diff : oaicompat_msg_diffs) {
        add_delta(server_chat_msg_diff_to_json_oaicompat(diff));
    }

    if (!deltas.empty()) {
        auto & last_json = deltas[deltas.size() - 1];
        GGML_ASSERT(last_json.at("choices").size() >= 1);

        if (prob_output.probs.size() > 0) {
            last_json.at("choices").at(0)["logprobs"] = json {
                {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
            };
        }

        if (stats.is_set()) {
            last_json["timings"] = stats.to_json();
        }
        if (is_progress) {
            last_json["prompt_progress"] = progress.to_json();
        }
    }

    return deltas;
}

json server_task_result_cmpl_partial::to_json_oaicompat_resp() {
    std::vector<json> events;

    if (!oai_resp_created) {
        events.push_back(json {
            {"event", "response.created"},
            {"data", json {
                {"type", "response.created"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    } else if (is_progress) {
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    }

    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", 0},
                        {"item", json {
                            {"id",                oai_resp_reasoning_id},
                            {"summary",           json::array()},
                            {"type",              "reasoning"},
                            {"content",           json::array()},
                            {"encrypted_content", ""},
                            {"status",            "in_progress"},
                        }},
                    }},
                });
                thinking_block_started = true;
            }
            events.push_back(json {
                {"event", "response.reasoning_text.delta"},
                {"data", json {
                    {"type",    "response.reasoning_text.delta"},
                    {"output_index", 0},
                    {"content_index", 0},
                    {"delta",   diff.reasoning_content_delta},
                    {"item_id", oai_resp_reasoning_id},
                }},
            });
        }

        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"item", json {
                            {"content", json::array()},
                            {"id",      oai_resp_message_id},
                            {"role",    "assistant"},
                            {"status",  "in_progress"},
                            {"type",    "message"},
                        }},
                    }},
                });
                events.push_back(json {
                    {"event", "response.content_part.added"},
                    {"data", json {
                        {"type",    "response.content_part.added"},
                        {"item_id", oai_resp_message_id},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"content_index", 0},
                        {"part", json {
                            {"type", "output_text"},
                            {"text", ""},
                        }},
                    }},
                });
                text_block_started = true;
            }
            events.push_back(json {
                {"event", "response.output_text.delta"},
                {"data", json {
                    {"type",    "response.output_text.delta"},
                    {"item_id", oai_resp_message_id},
                    {"output_index", anthropic_has_reasoning ? 1 : 0},
                    {"content_index", 0},
                    {"delta",   diff.content_delta},
                }},
            });
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(json {
                {"event", "response.output_item.added"},
                {"data", json {
                    {"type",  "response.output_item.added"},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                    {"item", json {
                        {"id",        "fc_" + diff.tool_call_delta.id},
                        {"arguments", ""},
                        {"call_id",   "call_" + diff.tool_call_delta.id},
                        {"name",      diff.tool_call_delta.name},
                        {"type",      "function_call"},
                        {"status",    "in_progress"},
                    }},
                }},
            });
            oai_resp_fc_id = diff.tool_call_delta.id;
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(json {
                {"event", "response.function_call_arguments.delta"},
                {"data", json {
                    {"type",    "response.function_call_arguments.delta"},
                    {"delta",   diff.tool_call_delta.arguments},
                    {"item_id", "fc_" + oai_resp_fc_id},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                }},
            });
        }
    }

    if (!events.empty()) {
        json & data = events.back().at("data");
        if (stats.is_set()) {
            data["timings"] = stats.to_json();
        }
        if (is_progress) {
            data["prompt_progress"] = progress.to_json();
        }
    }

    return events;
}

json server_task_result_cmpl_partial::to_json_oaicompat_asr() {
    json event = json {
        {"type", "transcript.text.delta"},
        {"delta", content.text},
    };
    return event;
}

json server_task_result_cmpl_partial::to_json_anthropic() {
    json events = json::array();
    bool first = (n_decoded == 1);
    // use member variables to track block state across streaming calls
    // (anthropic_thinking_block_started, anthropic_text_block_started)

    if (first) {
        events.push_back({
            {"event", "message_start"},
            {"data", {
                {"type", "message_start"},
                {"message", {
                    {"id", oaicompat_cmpl_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", json::array()},
                    {"model", oaicompat_model},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"cache_read_input_tokens", n_prompt_tokens_cache},
                        {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
                        {"output_tokens", 0}
                    }}
                }}
            }}
        });
    }

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    // use anthropic_has_reasoning (set in update()) to know if ANY reasoning was generated
    size_t text_block_index     = anthropic_has_reasoning ? 1 : 0;

    // use local copies of streaming state (copied from task_result_state in update())
    // these reflect the state BEFORE this chunk was processed
    bool thinking_started = thinking_block_started;
    bool text_started     = text_block_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            // use anthropic_has_reasoning for thinking block count (persists across calls)
            size_t content_block_index = (anthropic_has_reasoning ? 1 : 0) + (text_started ? 1 : 0) + diff.tool_call_index;

            if (!diff.tool_call_delta.name.empty()) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", diff.tool_call_delta.id},
                            {"name", diff.tool_call_delta.name}
                        }}
                    }}
                });
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    return events;
}

//
// server_task_result_embd
//
json server_task_result_embd::to_json() {
    return res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? to_json_oaicompat()
        : to_json_non_oaicompat();
}

json server_task_result_embd::to_json_non_oaicompat() {
    return json {
        {"index",     index},
        {"embedding", embedding},
    };
}

json server_task_result_embd::to_json_oaicompat() {
    return json {
        {"index",            index},
        {"embedding",        embedding[0]},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_rerank
//
json server_task_result_rerank::to_json() {
    return json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_error
//
json server_task_result_error::to_json() {
    json res = format_error_response(err_msg, err_type);
    if (err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        res["n_prompt_tokens"] = n_prompt_tokens;
        res["n_ctx"]           = n_ctx;
    }
    return res;
}

//
// server_task_result_metrics
//
json server_task_result_slots::to_json() {
    return slots_data;
}

json server_task_result_metrics::to_json() {
    // not used, /metrics renders prometheus text via to_metrics()
    return json{};
}

// metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
std::string server_task_result_metrics::to_metrics() {
    const std::vector<metric_item> counters = {
        {
            "prompt_tokens_total",
            "Number of prompt tokens processed, excluding cached tokens",
            (double) metrics.prompt.count
        }, {
            "prompt_tokens_cached_total",
            "Number of prompt tokens reused from the cache",
            (double) metrics.n_prompt_cached
        }, {
            "prompt_seconds_total",
            "Total time spent processing prompts",
            metrics.prompt.time / 1.e6
        }, {
            "tokens_predicted_total",
            "Number of generation tokens processed",
            (double) metrics.predict.count
        }, {
            "tokens_predicted_seconds_total",
            "Total time spent generating tokens",
            metrics.predict.time / 1.e6
        }, {
            "n_decode_total",
            "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
            (double) metrics.n_decode
        }, {
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            (double) metrics.n_tokens_max
        }, {
            "spec_decode_num_draft_tokens_total",
            "Speculative: Total draft tokens generated",
            (double) metrics.n_draft_tokens
        }, {
            "spec_decode_num_accepted_tokens_total",
            "Speculative: Total draft tokens accepted by the target model",
            (double) metrics.n_draft_accepted
        }, {
            "spec_decode_num_drafts_total",
            "Speculative: Total speculative decoding verification steps",
            (double) metrics.n_draft_verif_steps
        },
    };

    const std::vector<metric_item> gauges = {
        {
            "prompt_tokens_seconds",
            "Average prompt throughput in tokens/s",
            metrics.prompt_bucket.n_per_second()
        }, {
            "predicted_tokens_seconds",
            "Average generation throughput in tokens/s",
            metrics.predict_bucket.n_per_second()
        }, {
            "requests_processing",
            "Number of requests processing",
            (double) n_processing_slots
        }, {
            "requests_deferred",
            "Number of requests deferred",
            (double) n_tasks_deferred
        }, {
            "n_busy_slots_per_decode",
            "Average number of busy slots per llama_decode() call",
            (double) metrics.n_busy_slots / std::max((double) metrics.n_decode, 1.0)
        },
    };

    std::stringstream prometheus;

    auto add_items = [&prometheus](const char * type, const std::vector<metric_item> & items) {
        for (const auto & item : items) {
            prometheus << "# HELP llamacpp:" << item.name << " " << item.description << "\n"
                       << "# TYPE llamacpp:" << item.name << " " << type             << "\n"
                       << "llamacpp:"        << item.name << " " << item.value       << "\n";
        }
    };

    add_items("counter", counters);
    add_items("gauge",   gauges);

    // labeled counter: one time series per draft position
    if (!metrics.n_accepted_per_pos.empty()) {
        prometheus << "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total"
                      " Accepted tokens per draft position\n"
                   << "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n";
        for (size_t i = 0; i < metrics.n_accepted_per_pos.size(); i++) {
            prometheus << "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\""
                       << i << "\"} " << metrics.n_accepted_per_pos[i] << "\n";
        }
    }

    return prometheus.str();
}

//
// server_task_result_slot_save_load
//
json server_task_result_slot_save_load::to_json() {
    if (is_save) {
        return json {
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   n_tokens },
            { "n_written", n_bytes },
            { "timings", {
                { "save_ms", t_ms }
            }},
        };
    }

    return json {
        { "id_slot",    id_slot },
        { "filename",   filename },
        { "n_restored", n_tokens },
        { "n_read",     n_bytes },
        { "timings", {
            { "restore_ms", t_ms }
        }},
    };
}

//
// server_task_result_slot_erase
//
json server_task_result_slot_erase::to_json() {
    return json {
        { "id_slot",  id_slot },
        { "n_erased", n_erased },
    };
}

//
// server_task_result_get_lora
//

json server_task_result_get_lora::to_json() {
    json result = json::array();
    for (size_t i = 0; i < loras.size(); ++i) {
        auto & lora = loras[i];
        json entry = {
            {"id",            i},
            {"path",          lora.info.path},
            {"scale",         lora.info.scale},
            {"task_name",     lora.info.task_name},
            {"prompt_prefix", lora.info.prompt_prefix},
        };
        if (!lora.alora_invocation_tokens.empty()) {
            entry["alora_invocation_string"] = lora.alora_invocation_string;
            entry["alora_invocation_tokens"] = lora.alora_invocation_tokens;
        }
        result.push_back(std::move(entry));
    }
    return result;
}

//
// server_task_result_apply_lora
//

json server_task_result_apply_lora::to_json() {
    return json {{ "success", true }};
}

//
// server_prompt_cache
//
size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size()) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt.size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size()) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    std::vector<uint8_t> state_data_tgt;
    std::vector<uint8_t> state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
        /*.conv_id =*/ {},
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_best(const server_prompt & prompt, const server_tokens & tokens_new) const {
    const auto usable = [&](const std::pair<size_t, size_t> & m, const server_prompt & p) {
        return server_state_serves(m, p.tokens.size(), tokens_new.size(), can_cut, p.resumes_from()) > 0;
    };

    const auto m_slot = match(prompt.tokens, tokens_new);
    const bool slot_ok = prompt.tokens.size() > 0 && usable(m_slot, prompt);   // else: any cache entry wins

    float f_keep_best = slot_ok ? float(m_slot.first) / prompt.tokens.size() : -1.0f;
    float f_sim_best  = slot_ok ? float(m_slot.second) / tokens_new.size() : 0.0f;

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.end();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.begin(); it != states.end(); ++it) {
        const auto m = match(it->prompt.tokens, tokens_new);

        const float f_keep_cur = float(m.first) / it->prompt.tokens.size();
        const float f_sim_cur  = float(m.second) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7zu, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), m.second, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f || !usable(m, it->prompt)) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;

            it_best = it;
        }
    }

    if (it_best != states.end()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

int server_prompt_cache::peek(const server_prompt & prompt, const server_tokens & tokens_new) const {
    const auto it = find_best(prompt, tokens_new);
    return it == states.end() ? -1 : (int) match(it->prompt.tokens, tokens_new).second;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
                               std::string * conv_id_out) {
    // find_best is const: an empty erase turns its const_iterator into an iterator (erases nothing)
    const auto it_found = find_best(prompt, tokens_new);
    auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        {
            auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }

            data.clear();
            data.shrink_to_fit();
        }

        {
            auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }

                data.clear();
                data.shrink_to_fit();
            }
        }

        prompt = std::move(it_best->prompt);
        if (conv_id_out) {
            *conv_id_out = it_best->conv_id;
        }

        states.erase(it_best);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB, chat '%s'\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0),
                state.conv_id.c_str());   // the chat id (with --cache-disk), for checking erase / clear
    }
}

//
// server_cache_disk (--cache-disk)
//

namespace {

constexpr char     CD_MAGIC[8]   = { 'T', 'K', 'W', 'I', 'N', 'G', 'C', 'D' };
constexpr char     CD_END[8]     = { 'T', 'K', 'W', 'I', 'N', 'G', 'E', 'N' };
constexpr size_t   CD_MAX_OPENINGS = 12;   // the shared openings kept per model and settings (e.g. three parts x four thinking levels)
constexpr size_t   CD_MAX_OPENINGS_ALL = 48;   // and in all
constexpr uint32_t CD_VERSION    = 8;      // 2: + draft / control-vector / checkpoint / LoRA fields, the body checksum;
                                           // 3: + the second chat-id hash, the model overrides, the draft's flash attention;
                                           // 4: + kind 2 (a chat's "start of message" snapshot) and, in a chat /
                                           //    prefix file, the list of the chat's snapshot positions kept in their own files;
                                           // 5: + kv_unified, swa_full, n_ubatch at the header's end
                                           // 6: + the K / V rotation sizes of the target and draft caches;
                                           //    a format-5 file is still read: its rotation is the default rule's
                                           // 8: a chat with media: its tokens with the media's ids (written only then,
                                           //    a chat of text alone stays readable for a server before it);
                                           // 7: + a cut reply's kept next word (server_prompt::next); older files have none
constexpr uint32_t CD_VERSION_MIN = 5;     // the oldest format this server reads

static bool cd_version_ok(uint32_t v) {
    return v >= CD_VERSION_MIN && v <= CD_VERSION;
}
constexpr int64_t  CD_TMP_AGE_US = 3600ll*1000000;   // a .tmp file of a writer that is still alive and older than this is stale

// the fixed part of a file, in this order
struct cd_header {
    uint32_t version   = 0;
    uint32_t kind      = 0;   // 0 = prefix, 1 = chat
    server_cache_disk::config cfg;
    uint64_t chat_hash = 0;
    uint64_t chat_check = 0;
    uint64_t lora_hash = 0;
    int64_t  t_write   = 0;
    uint64_t n_tokens  = 0;
    uint64_t total     = 0;   // the whole file's size
    int32_t  next      = LLAMA_TOKEN_NULL;   // format 7: server_prompt::next, next_at, next_from
    int32_t  next_at   = -1;
    int32_t  next_from = -1;
};

inline uint64_t cd_rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

// the body checksum: a 64-bit multiply-rotate hash over 16 bytes per step in two lanes (several GB/s); not cryptographic -
// it finds damage, the header's fingerprint finds other models / settings
uint64_t cd_mix(uint64_t h, const void * data, size_t n) {
    constexpr uint64_t K1 = 0x9E3779B97F4A7C15ull, K2 = 0xC2B2AE3D27D4EB4Full;
    const uint8_t * b = (const uint8_t *) data;
    uint64_t a = h ^ (n * K2);
    uint64_t c = h + K1;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint64_t w0, w1;
        memcpy(&w0, b + i, 8);
        memcpy(&w1, b + i + 8, 8);
        a = cd_rotl(a ^ (w0 * K2), 31) * K1;
        c = cd_rotl(c ^ (w1 * K2), 29) * K1;
    }
    for (; i < n; i++) {
        a = (a ^ b[i]) * 0x100000001B3ull;
    }
    uint64_t r = a ^ cd_rotl(c, 17);
    r ^= r >> 33; r *= K2; r ^= r >> 29;
    return r;
}

// cd_mix over n bytes that arrive in pieces: the same value as one cd_mix call over all of them (n seeds it, so it is
// given first), so a state written or read a piece at a time keeps the file's checksum - and its bytes - unchanged
struct cd_mix_stream {
    static constexpr uint64_t K1 = 0x9E3779B97F4A7C15ull, K2 = 0xC2B2AE3D27D4EB4Full;
    uint64_t a = 0, c = 0;
    uint8_t  carry[16] = {};
    size_t   n_carry = 0;

    void begin(uint64_t h, uint64_t n) {
        a = h ^ (n * K2);
        c = h + K1;
        n_carry = 0;
    }
    void word(const uint8_t * b) {
        uint64_t w0, w1;
        memcpy(&w0, b, 8);
        memcpy(&w1, b + 8, 8);
        a = cd_rotl(a ^ (w0 * K2), 31) * K1;
        c = cd_rotl(c ^ (w1 * K2), 29) * K1;
    }
    void update(const void * data, size_t len) {
        const uint8_t * b = (const uint8_t *) data;
        if (n_carry > 0) {
            const size_t take = std::min(16 - n_carry, len);
            memcpy(carry + n_carry, b, take);
            n_carry += take; b += take; len -= take;
            if (n_carry < 16) {
                return;
            }
            word(carry);
            n_carry = 0;
        }
        for (; len >= 16; b += 16, len -= 16) {
            word(b);
        }
        memcpy(carry, b, len);
        n_carry = len;
    }
    uint64_t finish() {
        for (size_t i = 0; i < n_carry; i++) {
            a = (a ^ carry[i]) * 0x100000001B3ull;
        }
        uint64_t r = a ^ cd_rotl(c, 17);
        r ^= r >> 33; r *= K2; r ^= r >> 29;
        return r;
    }
};

// the pieces of a streamed state, bounded so the server never holds a whole context in memory
static constexpr size_t CD_STATE_PIECE = 32u*1024*1024;

// checked once: cd_mix_stream over pieces of every split must equal one cd_mix call
static bool cd_mix_stream_check() {
    std::vector<uint8_t> d(1000);
    for (size_t i = 0; i < d.size(); i++) {
        d[i] = (uint8_t) (i*131 + 7);
    }
    for (size_t n : { (size_t) 0, (size_t) 15, (size_t) 16, (size_t) 17, (size_t) 1000 }) {
        for (size_t step : { (size_t) 1, (size_t) 3, (size_t) 16, (size_t) 37, (size_t) 1000 }) {
            cd_mix_stream st;
            st.begin(0x1234, n);
            for (size_t i = 0; i < n; i += step) {
                st.update(d.data() + i, std::min(step, n - i));
            }
            if (st.finish() != cd_mix(0x1234, d.data(), n)) {
                return false;
            }
        }
    }
    return true;
}

// writes (f) or only counts (f == nullptr); while `hashing`, every piece also goes into the checksum
struct cd_writer {
    FILE *   f       = nullptr;
    bool     ok      = true;
    uint64_t n       = 0;
    bool     hashing = false;
    uint64_t hash    = 0;
    int64_t  t_hash_us = 0;
    void bytes(const void * p, size_t len) {
        if (hashing && len > 0) {
            const int64_t t0 = ggml_time_us();
            hash = cd_mix(hash, p, len);
            t_hash_us += ggml_time_us() - t0;
        }
        if (f) {
            ok = ok && (len == 0 || fwrite(p, 1, len, f) == len);
        }
        n += len;
    }
    template <typename T> void put(const T & v) { bytes(&v, sizeof(T)); }
    void blob(const std::vector<uint8_t> & v) { put<uint64_t>(v.size()); bytes(v.data(), v.size()); }

    // a blob of len bytes written in pieces (stream_bytes), the same bytes and checksum as blob()
    cd_mix_stream st = {};
    void stream_begin(uint64_t len) { put<uint64_t>(len); if (hashing) { st.begin(hash, len); } }
    void stream_bytes(const void * p, size_t len) {
        if (hashing && len > 0) {
            const int64_t t0 = ggml_time_us();
            st.update(p, len);
            t_hash_us += ggml_time_us() - t0;
        }
        if (f) {
            ok = ok && (len == 0 || fwrite(p, 1, len, f) == len);
        }
        n += len;
    }
    void stream_end() { if (hashing) { hash = st.finish(); } }
};

// every length is checked against the bytes left in the file before anything is allocated
struct cd_reader {
    FILE *   f       = nullptr;
    uint64_t fsize   = 0;
    bool     ok      = true;
    uint64_t pos     = 0;
    bool     hashing = false;
    uint64_t hash    = 0;
    int64_t  t_hash_us = 0;
    uint64_t left() const { return pos <= fsize ? fsize - pos : 0; }
    void bytes(void * p, uint64_t len) {
        if (!ok || len > left()) { ok = false; return; }
        ok = len == 0 || fread(p, 1, len, f) == len;
        pos += len;
        if (ok && hashing && len > 0) {
            const int64_t t0 = ggml_time_us();
            hash = cd_mix(hash, p, len);
            t_hash_us += ggml_time_us() - t0;
        }
    }
    template <typename T> void get(T & v) { bytes(&v, sizeof(T)); }
    void blob(std::vector<uint8_t> & v) {
        uint64_t len = 0;
        get(len);
        if (!ok || len > left()) { ok = false; return; }
        v.resize(len);
        bytes(v.data(), len);
    }

    // a blob whose length was read with get(), read in pieces (stream_bytes): the same checksum as blob()
    cd_mix_stream st = {};
    void stream_begin(uint64_t len) { if (hashing) { st.begin(hash, len); } }
    bool stream_bytes(void * p, uint64_t len) {
        if (!ok || len > left()) { ok = false; return false; }
        ok = len == 0 || fread(p, 1, len, f) == len;
        pos += len;
        if (ok && hashing && len > 0) {
            const int64_t t0 = ggml_time_us();
            st.update(p, len);
            t_hash_us += ggml_time_us() - t0;
        }
        return ok;
    }
    void stream_end() { if (hashing) { hash = st.finish(); } }
};

void cd_put_header(cd_writer & w, const cd_header & h) {
    w.bytes(CD_MAGIC, sizeof(CD_MAGIC));
    w.put(h.version); w.put(h.kind);
    w.put(h.cfg.model_bytes); w.put(h.cfg.gguf_hash); w.put(h.cfg.draft_bytes); w.put(h.cfg.draft_hash); w.put(h.cfg.ctrl_hash);
    w.put(h.cfg.ovr_hash);
    w.put(h.cfg.n_ctx); w.put(h.cfg.type_k); w.put(h.cfg.type_v); w.put(h.cfg.type_k_dft); w.put(h.cfg.type_v_dft);
    w.put(h.cfg.n_seq); w.put(h.cfg.has_draft); w.put(h.cfg.flash_attn); w.put(h.cfg.flash_attn_dft); w.put(h.cfg.n_ckpt_max);
    w.put(h.cfg.state_ver);
    w.put(h.chat_hash); w.put(h.chat_check); w.put(h.lora_hash); w.put(h.t_write); w.put(h.n_tokens); w.put(h.total);
    w.put(h.cfg.kv_unified); w.put(h.cfg.swa_full); w.put(h.cfg.n_ubatch);   // format 5
    if (h.version >= 6) {
        w.put(h.cfg.rot_k); w.put(h.cfg.rot_v); w.put(h.cfg.rot_k_dft); w.put(h.cfg.rot_v_dft);   // format 6
    }
    if (h.version >= 7) {
        w.put(h.next); w.put(h.next_at); w.put(h.next_from);   // format 7
    }
}

// false = not a file of this tier (bad magic or a truncated header); the version is checked by the caller
bool cd_get_header(cd_reader & r, cd_header & h) {
    char magic[8];
    r.bytes(magic, sizeof(magic));
    if (!r.ok || memcmp(magic, CD_MAGIC, sizeof(magic)) != 0) {
        return false;
    }
    r.get(h.version);
    if (!r.ok || !cd_version_ok(h.version)) {
        return r.ok;   // another format: the caller refuses it by its version, without reading fields it does not know
    }
    r.get(h.kind);
    r.get(h.cfg.model_bytes); r.get(h.cfg.gguf_hash); r.get(h.cfg.draft_bytes); r.get(h.cfg.draft_hash); r.get(h.cfg.ctrl_hash);
    r.get(h.cfg.ovr_hash);
    r.get(h.cfg.n_ctx); r.get(h.cfg.type_k); r.get(h.cfg.type_v); r.get(h.cfg.type_k_dft); r.get(h.cfg.type_v_dft);
    r.get(h.cfg.n_seq); r.get(h.cfg.has_draft); r.get(h.cfg.flash_attn); r.get(h.cfg.flash_attn_dft); r.get(h.cfg.n_ckpt_max);
    r.get(h.cfg.state_ver);
    r.get(h.chat_hash); r.get(h.chat_check); r.get(h.lora_hash); r.get(h.t_write); r.get(h.n_tokens); r.get(h.total);
    r.get(h.cfg.kv_unified); r.get(h.cfg.swa_full); r.get(h.cfg.n_ubatch);   // format 5
    if (h.version >= 6) {
        r.get(h.cfg.rot_k); r.get(h.cfg.rot_v); r.get(h.cfg.rot_k_dft); r.get(h.cfg.rot_v_dft);
    } else {
        h.cfg.rot_k = h.cfg.rot_v = h.cfg.rot_k_dft = h.cfg.rot_v_dft = -2;   // format 5: saved under the default rule
    }
    if (h.version >= 7) {
        r.get(h.next); r.get(h.next_at); r.get(h.next_from);
    }
    return r.ok;
}

// the smallest checkpoint record (n_tokens, id_task, pos_min, pos_max, three empty blobs), for bounding a count
constexpr uint64_t CD_CKPT_MIN_BYTES = 8 + 4 + 4 + 4 + 8 + 8 + 8;

int64_t cd_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string cd_hex(uint64_t v) {
    char buf[17];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return buf;
}

bool cd_is_entry_name(const std::string & n) {
    const auto ok_hex = [&](size_t from) {
        if (n.size() != from + 16 + 6 || n.compare(from + 16, 6, ".state") != 0) {
            return false;
        }
        for (size_t i = from; i < from + 16; i++) {
            if (!isxdigit((unsigned char) n[i])) {
                return false;
            }
        }
        return true;
    };
    // snap-<16 hex chat>-<16 hex n_tokens>.state
    const auto ok_snap = [&]() {
        if (n.size() != 5 + 16 + 1 + 16 + 6 || n.rfind("snap-", 0) != 0 || n[21] != '-' || n.compare(38, 6, ".state") != 0) {
            return false;
        }
        for (size_t i = 5; i < 38; i++) {
            if (i != 21 && !isxdigit((unsigned char) n[i])) {
                return false;
            }
        }
        return true;
    };
    return (n.rfind("chat-", 0) == 0 && ok_hex(5)) || (n.rfind("open-", 0) == 0 && ok_hex(5)) || (n.rfind("prefix-", 0) == 0 && ok_hex(7)) || ok_snap();
}

// A temp file is "<entry>.<pid>.<nonce>.tmp" - this process's id and a random value drawn once - so the
// unfinished write a dead writer left can never block a new save (the old "<entry>.tmp" did, until it was an hour old)
const std::string & cd_tmp_suffix() {
    static const std::string suffix = [] {
        uint64_t nonce = 0;
        try {
            std::random_device rd;
            nonce = ((uint64_t) rd() << 32) ^ (uint64_t) rd();
        } catch (const std::exception &) {
            nonce = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        }
#ifndef _WIN32
        const long long pid = (long long) getpid();
#else
        const long long pid = (long long) _getpid();
#endif
        char buf[64];
        snprintf(buf, sizeof(buf), ".%lld.%016llx.tmp", pid, (unsigned long long) nonce);
        return std::string(buf);
    }();
    return suffix;
}

// a temp file of this tier: "<entry>.<pid>.<16 hex>.tmp" (pid > 0) or the old "<entry>.tmp" (pid = 0); false = not one
bool cd_parse_tmp(const std::string & name, long long & pid) {
    if (name.size() <= 4 || name.compare(name.size() - 4, 4, ".tmp") != 0) {
        return false;
    }
    const std::string base = name.substr(0, name.size() - 4);
    if (cd_is_entry_name(base)) {
        pid = 0;
        return true;
    }
    const size_t dot_nonce = base.rfind('.');
    if (dot_nonce == std::string::npos || base.size() - dot_nonce - 1 != 16 ||
        base.find_first_not_of("0123456789abcdef", dot_nonce + 1) != std::string::npos) {   // 16 hex digits
        return false;
    }
    const size_t dot_pid = base.rfind('.', dot_nonce - 1);
    if (dot_pid == std::string::npos || !cd_is_entry_name(base.substr(0, dot_pid))) {
        return false;
    }
    const std::string spid = base.substr(dot_pid + 1, dot_nonce - dot_pid - 1);
    if (spid.empty() || spid.find_first_not_of("0123456789") != std::string::npos) {
        return false;
    }
    pid = atoll(spid.c_str());
    return pid > 0;
}

// whether a process with that id exists (EPERM: it exists, another user's)
bool cd_pid_alive(long long pid) {
#ifndef _WIN32
    return pid > 0 && (kill((pid_t) pid, 0) == 0 || errno == EPERM);
#else
    HANDLE process = pid > 0 && pid <= 0xffffffffll ? OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid) : nullptr;
    if (!process) {
        return pid > 0 && GetLastError() == ERROR_ACCESS_DENIED;
    }
    DWORD code = 0;   // (an ended process keeps its id while something still holds a handle to it)
    const bool alive = !GetExitCodeProcess(process, &code) || code == STILL_ACTIVE;
    CloseHandle(process);
    return alive;
#endif
}

// three answers: this tier's file / readable but not this tier's / cannot be read (EACCES, EMFILE, ...: never "not ours")
enum cd_magic_answer { CD_MAGIC_YES, CD_MAGIC_NO, CD_MAGIC_UNREADABLE };

cd_magic_answer cd_magic(const std::string & path) {
    char magic[8];
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return CD_MAGIC_UNREADABLE;
    }
    const size_t n = fread(magic, 1, sizeof(magic), f);
    const bool err = ferror(f) != 0;
    fclose(f);
    if (err) {
        return CD_MAGIC_UNREADABLE;
    }
    return n == sizeof(magic) && memcmp(magic, CD_MAGIC, sizeof(magic)) == 0 ? CD_MAGIC_YES : CD_MAGIC_NO;
}

// an entry's tokens, right after the header: the ids alone, or (format 8, a chat with media) server_tokens::serialize()
static server_tokens cd_get_tokens(cd_reader & r, const cd_header & h, bool has_mtmd) {
    uint64_t n = h.n_tokens;
    if (h.version >= 8) {
        r.get(n);
        if (n % sizeof(llama_token) != 0) {
            r.ok = false;
        }
        n /= sizeof(llama_token);
    }
    if (!r.ok || n > r.left() / sizeof(llama_token) || (sizeof(size_t) < 8 && n > SIZE_MAX / sizeof(llama_token))) {
        throw std::runtime_error("damaged token count");
    }
    llama_tokens ids((size_t) n);
    r.bytes(ids.data(), n*sizeof(llama_token));
    if (!r.ok) {
        throw std::runtime_error("truncated tokens");
    }
    server_tokens res = h.version >= 8 ? server_tokens::deserialize(ids, has_mtmd) : server_tokens(ids, has_mtmd);
    if (res.size() != h.n_tokens) {
        throw std::runtime_error("damaged tokens");
    }
    return res;
}

// /proc/meminfo's Dirty and Writeback in kB (-1 when not available)
void cd_meminfo(int64_t & dirty_kb, int64_t & wb_kb) {
    dirty_kb = -1;
    wb_kb    = -1;
#ifdef __linux__
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            long long v = 0;
            if (sscanf(line, "Dirty: %lld kB", &v) == 1) {
                dirty_kb = v;
            } else if (sscanf(line, "Writeback: %lld kB", &v) == 1) {
                wb_kb = v;
            }
        }
        fclose(f);
    }
#endif
}

// a directory's own entry is flushed too, so a rename survives a power cut
void cd_fsync_dir(const std::string & dir) {
#ifndef _WIN32
    const int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
        fsync(fd);
        close(fd);
    }
#else
    GGML_UNUSED(dir);
#endif
}

// a new file, owner-only (0600), never through a link: O_EXCL | O_NOFOLLOW. Something already at that name: a symlink (or
// anything that is not a regular file) is removed - unlink never touches a link's target - and the create is tried once more;
// a regular file there is another writer's (or a stale write): the create fails (EEXIST) and the caller logs it
FILE * cd_create(const std::string & path) {
#ifndef _WIN32
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0 && errno == EEXIST) {
        struct stat st;
        if (lstat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) {
            SRV_WRN("cache-disk: '%s' existed and was not a regular file (a link?); removed without following it\n", path.c_str());
            if (unlink(path.c_str()) == 0) {
                fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            }
        } else {
            errno = EEXIST;
        }
    }
    if (fd < 0) {
        return nullptr;
    }
    FILE * f = fdopen(fd, "wb");
    if (!f) {
        const int err = errno;
        close(fd);
        errno = err;
    }
    return f;
#else
    return fopen(path.c_str(), "wb");
#endif
}

} // namespace

bool server_cache_disk::config::operator==(const config & o) const {
    return diff(o).empty();
}

std::string server_cache_disk::config::diff(const config & o) const {
    if (model_bytes != o.model_bytes) return string_format("model files %llu B, this server %llu B", (unsigned long long) o.model_bytes, (unsigned long long) model_bytes);
    if (gguf_hash   != o.gguf_hash)   return "another GGUF header (another model file)";
    if (draft_bytes != o.draft_bytes || draft_hash != o.draft_hash) return "another draft model";
    if (ctrl_hash   != o.ctrl_hash)   return "other control vectors";
    if (ovr_hash    != o.ovr_hash)    return "other model overrides (RoPE / YaRN / --override-kv)";
    if (const uint32_t at = std::max(n_ctx_rope, o.n_ctx_rope); at > 0 && (n_ctx_seq() > at) != (o.n_ctx_seq() > at)) {
        return string_format("n_ctx %u, this server %u: the model rotates by other factors above %u", o.n_ctx, n_ctx, at);
    }
    if (type_k      != o.type_k)      return string_format("K cache type %d, this server %d", o.type_k, type_k);
    if (type_v      != o.type_v)      return string_format("V cache type %d, this server %d", o.type_v, type_v);
    if (type_k_dft  != o.type_k_dft)  return string_format("draft K cache type %d, this server %d", o.type_k_dft, type_k_dft);
    if (type_v_dft  != o.type_v_dft)  return string_format("draft V cache type %d, this server %d", o.type_v_dft, type_v_dft);
    if (n_seq       != o.n_seq)       return string_format("n_seq %u, this server %u", o.n_seq, n_seq);
    if (has_draft   != o.has_draft)   return string_format("draft context %u, this server %u", o.has_draft, has_draft);
    if (flash_attn  != o.flash_attn)  return string_format("flash attention %d, this server %d", o.flash_attn, flash_attn);
    if (flash_attn_dft != o.flash_attn_dft) return string_format("draft flash attention %d, this server %d", o.flash_attn_dft, flash_attn_dft);
    if (n_ckpt_max  != o.n_ckpt_max)  return string_format("ctx-checkpoints %d, this server %d", o.n_ckpt_max, n_ckpt_max);
    if (state_ver   != o.state_ver)   return string_format("state format %u, this server %u", o.state_ver, state_ver);
    if (kv_unified  != o.kv_unified)  return string_format("kv-unified %u, this server %u", o.kv_unified, kv_unified);
    if (swa_full    != o.swa_full)    return string_format("swa-full %u, this server %u", o.swa_full, swa_full);
    if (n_ubatch    != o.n_ubatch)    return string_format("n_ubatch %u, this server %u", o.n_ubatch, n_ubatch);
    // A state restored under another K / V rotation would silently attend with wrongly rotated keys
    // -2 = a format-5 file, saved under the default rule: it stands for the other side's default-rule size (either side may be
    // the file: read_header compares cfg.diff(file), the lookups file == cfg)
    const auto rot_diff = [](const char * what, int32_t a, int32_t a_def, int32_t b, int32_t b_def) -> std::string {
        const int32_t va = a == -2 ? b_def : a;
        const int32_t vb = b == -2 ? a_def : b;
        return va == vb ? "" : string_format("%s rotation %d, the other %d", what, vb, va);
    };
    for (const std::string & d : { rot_diff("K", rot_k, rot_k_def, o.rot_k, o.rot_k_def), rot_diff("V", rot_v, rot_v_def, o.rot_v, o.rot_v_def),
                                   rot_diff("draft K", rot_k_dft, rot_k_dft_def, o.rot_k_dft, o.rot_k_dft_def),
                                   rot_diff("draft V", rot_v_dft, rot_v_dft_def, o.rot_v_dft, o.rot_v_dft_def) }) {
        if (!d.empty()) return d;
    }
    return "";
}

uint64_t server_cache_disk::fnv1a(const void * data, size_t n, uint64_t h) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t server_cache_disk::chat_check_of(const std::string & conv_id) {
    return cd_mix(0x243F6A8885A308D3ull, conv_id.data(), conv_id.size());
}

uint64_t server_cache_disk::lora_hash_of(const std::vector<common_adapter_lora_info> & loras) {
    uint64_t h = 0;
    for (const auto & l : loras) {
        if (l.scale == 0.0f) {
            continue;   // an adapter at scale 0 does not change the state
        }
        if (h == 0) {
            h = 1469598103934665603ull;
        }
        h = fnv1a(l.path.data(), l.path.size(), h);
        h = fnv1a(&l.scale, sizeof(l.scale), h);
    }
    return h;
}

std::string server_cache_disk::chat_name(const std::string & conv_id) {
    return "chat-" + cd_hex(fnv1a(conv_id.data(), conv_id.size())) + ".state";
}

std::string server_cache_disk::snap_name(const std::string & conv_id, int64_t n_tokens) {
    return "snap-" + cd_hex(fnv1a(conv_id.data(), conv_id.size())) + "-" + cd_hex((uint64_t) n_tokens) + ".state";
}

uint64_t server_cache_disk::prefix_hash(const server_tokens & tokens, int64_t n) {
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i < n && i < (int64_t) tokens.size(); i++) {
        const llama_token t = tokens[i];
        h = fnv1a(&t, sizeof(t), h);
    }
    return h;
}

std::string server_cache_disk::prefix_name(const server_tokens & tokens, bool opening) {
    uint64_t h;
    if (tokens.has_media()) {   // (the ids alone are the same for any two pictures)
        const auto packed = tokens.serialize();
        h = fnv1a(packed.data(), packed.size());
    } else {
        h = prefix_hash(tokens, (int64_t) tokens.size());
    }
    return (opening ? "open-" : "prefix-") + cd_hex(h) + ".state";
}

bool server_cache_disk::read_header(const std::string & path, entry & e, bool with_tokens) const {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        e.why = "cannot open";
        return false;
    }
    cd_reader r { f, e.file_size };
    cd_header h;
    bool ok = false;
    try {
        if (!cd_get_header(r, h)) {
            e.why = "not a --cache-disk file (bad magic or a truncated header)";
        } else if (!cd_version_ok(h.version)) {
            e.why = string_format("file format %u, this server reads %u..%u", h.version, CD_VERSION_MIN, CD_VERSION);
        } else {
            e.t_write    = h.t_write;
            e.chat_hash  = h.chat_hash;
            e.chat_check = h.chat_check;
            e.lora_hash  = h.lora_hash;
            e.resumes_from = h.next != LLAMA_TOKEN_NULL && h.next_at == (int64_t) h.n_tokens ? h.next_from : -1;
            if (h.total != e.file_size) {
                e.why = string_format("truncated or damaged: %llu B on disk, the header says %llu B",
                        (unsigned long long) e.file_size, (unsigned long long) h.total);
            } else if (h.kind != e.kind()) {
                e.why = "its kind does not match its name";
            } else if (!(h.cfg == cfg)) {
                e.why = "saved under other settings: " + cfg.diff(h.cfg);
            } else if (!cfg.fits(h.n_tokens)) {
                e.why = string_format("%llu tokens, more than this server's context of %u", (unsigned long long) h.n_tokens, cfg.n_ctx_seq());
            } else if (e.is_snap) {
                // The snapshot's position, memory range and prefix hash open its (hashed) body
                int64_t sn = 0; int32_t pmin = 0, pmax = 0; uint64_t ph = 0;
                r.get(sn); r.get(pmin); r.get(pmax); r.get(ph);
                ok = r.ok && sn == (int64_t) h.n_tokens;
                // the name is snap_name(chat, n_tokens): a file renamed to another chat or position is refused
                if (ok && e.name.size() == 44 && e.name != "snap-" + cd_hex(h.chat_hash) + "-" + cd_hex((uint64_t) sn) + ".state") {
                    ok = false;
                    e.why = "its name does not match its chat or position";
                } else if (ok) {
                    e.snap_n_tokens = sn; e.snap_pos_min = pmin; e.snap_pos_max = pmax; e.snap_prefix = ph;
                } else if (e.why.empty()) {
                    e.why = "a damaged snapshot header";
                }
            } else if (with_tokens) {
                e.tokens = std::make_shared<const server_tokens>(cd_get_tokens(r, h, has_mtmd));
                ok = true;
            } else {
                ok = true;
            }
        }
    } catch (const std::exception & ex) {
        ok = false;
        e.why = std::string("cannot be read: ") + ex.what();
    }
    fclose(f);
    return ok;
}

// The engine's KV pieces (llama_state_seq_kv_link): a full state names them instead of holding their rows. An entry keeps its
// pieces by hard links (copies where there are none) in the folder <entry>.kvs next to it; the engine keeps its own in
// DIR/kv/<pid>-<n>. A piece with k names counts size / k at each, so the sum over the folders is the disk they take; a copy
// (a folder moved across drives) has one name and counts whole
static std::string cd_kvs_dir(const std::string & entry_path) {
    return entry_path + ".kvs";
}

static uint64_t cd_kvs_share(const std::string & folder) {
    namespace fs = std::filesystem;
    std::error_code ec;
    uint64_t s = 0;
    if (!fs::is_directory(folder, ec)) {
        return 0;
    }
    for (fs::recursive_directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code ec2;
        if (!it->is_regular_file(ec2)) {
            continue;
        }
        const uint64_t size = it->file_size(ec2);
        if (ec2) {
            continue;
        }
        const uint64_t links = fs::hard_link_count(it->path(), ec2);
        s += size / (ec2 || links == 0 ? 1 : links);
    }
    return s;
}

// every file of the folder `from` into `to` (made), by a hard link, else a copy; false when one could not be
static bool cd_kvs_link_all(const std::string & from, const std::string & to) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(to, ec);
    bool ok = fs::is_directory(to, ec);
    for (fs::directory_iterator it(from, ec), end; ok && !ec && it != end; it.increment(ec)) {
        std::error_code ec2;
        if (!it->is_regular_file(ec2)) {
            continue;
        }
        const fs::path dst = fs::path(to) / it->path().filename();
        fs::create_hard_link(it->path(), dst, ec2);
        if (ec2) {
            ec2.clear();
            fs::copy_file(it->path(), dst, fs::copy_options::overwrite_existing, ec2);
        }
        ok = !ec2;
    }
    return ok && !ec;
}

uint64_t server_cache_disk::kv_pool_bytes() const {
    return cd_kvs_share((std::filesystem::path(dir) / "kv").string());
}

bool server_cache_disk::init(const std::string & dir_in, double limit_gb, const config & cfg_in) {
    namespace fs = std::filesystem;
    dir         = dir_in;
    cfg         = cfg_in;
    limit_bytes = (uint64_t) (limit_gb * 1e9);   // limit_gb is checked by the argument parser (finite, > 0, <= 1e6)

    std::error_code ec;
    if (fs::create_directories(dir, ec)) {
        // created by this server: owner-only, as the files are
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace, ec);
        ec.clear();
    }
    if (!fs::is_directory(dir, ec)) {
        SRV_ERR("cache-disk: '%s' is not a directory that can be created (%s)\n", dir.c_str(), ec ? ec.message().c_str() : "not a directory");
        return false;
    }

    // the directory must take a new file: one owner-only probe file, written and deleted
    {
        const std::string probe = (fs::path(dir) / string_format(".cache-disk-probe-%lld", (long long) cd_now_us())).string();
        FILE * f = cd_create(probe);
        const int err = errno;
        bool ok = f != nullptr;
        if (f) {
            ok = fwrite("x", 1, 1, f) == 1;
            ok = (fclose(f) == 0) && ok;
            fs::remove(probe, ec);
        }
        if (!ok) {
            SRV_ERR("cache-disk: cannot write in '%s' (%s)\n", dir.c_str(), strerror(f ? EIO : err));
            return false;
        }
    }

    const int64_t now = cd_now_us();
    fs::directory_iterator it(dir, ec);
    for (; !ec && it != fs::directory_iterator(); it.increment(ec)) {
        const auto & de = *it;
        std::error_code ec2;
        if (!de.is_regular_file(ec2)) {
            continue;
        }
        const std::string name = de.path().filename().string();
        int64_t mtime_us = 0;
        {
            const auto ft = fs::last_write_time(de.path(), ec2);
            if (!ec2) {
                // the file clock's epoch is not the system clock's: convert through "now" on both clocks
                mtime_us = now - std::chrono::duration_cast<std::chrono::microseconds>(fs::file_time_type::clock::now() - ft).count();
            }
        }
        long long tmp_pid = 0;
        if (cd_parse_tmp(name, tmp_pid)) {
            // an unfinished write: removed when its writer is gone; a live writer's (another server's write in
            // progress in the same directory) only when it is over an hour old; the old "<entry>.tmp" form by age only
            const bool dead  = tmp_pid > 0 && !cd_pid_alive(tmp_pid);
            const bool stale = mtime_us > 0 && now - mtime_us > CD_TMP_AGE_US;
            if (dead || stale) {
                fs::remove(de.path(), ec2);
                SRV_WRN("cache-disk: removed the unfinished write %s (%s)%s\n", name.c_str(),
                        dead ? "its writer is gone" : "over an hour old", ec2 ? (" - failed: " + ec2.message()).c_str() : "");
            }
            continue;
        }
        if (!cd_is_entry_name(name)) {
            continue;   // not ours: never touched
        }
        const cd_magic_answer mg = cd_magic(de.path().string());
        if (mg == CD_MAGIC_NO) {
            SRV_INF("cache-disk: ignored %s: an entry name without this tier's magic (not ours: never counted, never deleted)\n", name.c_str());
            continue;
        }
        if (mg == CD_MAGIC_UNREADABLE) {
            SRV_WRN("cache-disk: ignored %s for now: it cannot be read (%s)\n", name.c_str(), strerror(errno));
            continue;
        }
        entry e;
        e.name      = name;
        e.is_chat   = name.rfind("chat-", 0) == 0;
        e.is_snap   = name.rfind("snap-", 0) == 0;
        e.is_open   = name.rfind("open-", 0) == 0;
        e.file_size = de.file_size(ec2);
        if (ec2) {
            e.file_size = 0;
        }
        e.t_write   = mtime_us;
        e.kv_bytes  = cd_kvs_share(cd_kvs_dir(de.path().string()));
        e.usable    = !ec2 && read_header(de.path().string(), e, true);
        if (e.usable && (e.is_snap || e.is_open) && mtime_us > e.t_write) {
            e.t_write = mtime_us;   // a snapshot or an opening used again has its file time refreshed, not its header
        }
        if (!e.usable) {
            if (ec2 && e.why.empty()) {
                e.why = "size unknown: " + ec2.message();
            }
            SRV_WRN("cache-disk: refused %s: %s (left in place; it leaves by the size limit)\n", name.c_str(), e.why.c_str());
        }
        index.push_back(std::move(e));
    }
    if (ec) {
        SRV_WRN("cache-disk: listing '%s' stopped early: %s\n", dir.c_str(), ec.message().c_str());
    }
    // the engine's KV pieces: a folder whose entry is gone (deleted while no server ran: the app does that) goes, and so do the
    // pieces of an engine that is gone (DIR/kv/<pid>-<n>; a piece a saved chat links stays in that chat's folder)
    {
        std::error_code ec2;
        for (fs::directory_iterator d(dir, ec2), end; !ec2 && d != end; d.increment(ec2)) {
            std::error_code ec3;
            const std::string fn = d->path().filename().string();
            if (d->is_directory(ec3) && fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".kvs") == 0 &&
                    !fs::exists(fs::path(dir) / fn.substr(0, fn.size() - 4), ec3)) {
                const auto n = fs::remove_all(d->path(), ec3);
                SRV_INF("cache-disk: removed %s: its entry is gone (%llu files)\n", fn.c_str(), (unsigned long long) n);
            }
        }
        for (fs::directory_iterator d(fs::path(dir) / "kv", ec2), end; !ec2 && d != end; d.increment(ec2)) {
            std::error_code ec3;
            long long pid = 0;
            if (d->is_directory(ec3) && sscanf(d->path().filename().string().c_str(), "%lld-", &pid) == 1 && pid > 0 &&
                    !cd_pid_alive(pid)) {
                fs::remove_all(d->path(), ec3);
            }
        }
    }

    SRV_INF("cache-disk: %s, limit %.3f GB, %zu entries (%zu usable), %.3f GB on disk\n", dir.c_str(), limit_bytes/1e9,
            index.size(), (size_t) std::count_if(index.begin(), index.end(), [](const entry & e) { return e.usable; }),
            total_bytes("")/1e9);
    return true;
}

uint64_t server_cache_disk::total_bytes(const std::string & except) const {
    uint64_t s = kv_pool_bytes();
    for (const auto & e : index) {
        if (e.name != except) {
            s += e.file_size + e.kv_bytes;
        }
    }
    return s;
}

size_t server_cache_disk_pins::set(const std::vector<std::string> & chat_ids) {
    std::unordered_set<uint64_t> h;
    for (const auto & id : chat_ids) {
        h.insert(server_cache_disk::fnv1a(id.data(), id.size()));
    }
    std::lock_guard<std::mutex> lock(mtx);
    hashes = std::move(h);
    return hashes.size();
}

bool server_cache_disk_pins::has(uint64_t chat_hash) const {
    std::lock_guard<std::mutex> lock(mtx);
    return hashes.count(chat_hash) > 0;
}

bool server_cache_disk::is_pinned(const entry & e) const {
    return pins && e.chat_hash != 0 && pins->has(e.chat_hash);   // an entry with no chat id has hash 0
}

// The order the size limit deletes in: the entries of chats that are not pinned first (a chat's state, its snapshots, and the
// entries with no chat id), the pinned chats' entries only when none of those is left; the one written longest ago first
// within each group
bool server_cache_disk::evicts_before(const entry & a, const entry & b) const {
    const bool pa = is_pinned(a) || a.is_open;   // (an opening serves every chat)
    const bool pb = is_pinned(b) || b.is_open;
    return pa != pb ? pb : a.t_write < b.t_write;
}

size_t server_cache_disk::oldest_entry(const std::function<bool(const entry &)> & kept) const {
    size_t oldest = SIZE_MAX;
    for (size_t i = 0; i < index.size(); i++) {
        if (!kept(index[i]) && (oldest == SIZE_MAX || evicts_before(index[i], index[oldest]))) {
            oldest = i;
        }
    }
    return oldest;
}

bool server_cache_disk::make_room(uint64_t room, const std::string & conv_id, const std::string & kv_dir) {
    finish();
    std::error_code ec;
    const auto here = std::filesystem::space(dir, ec), kv = std::filesystem::space(kv_dir, ec);
    if (ec || here.capacity != kv.capacity) {
        return false;
    }
    const uint64_t chat = conv_id.empty() ? 0 : fnv1a(conv_id.data(), conv_id.size());
    std::vector<std::string> undeletable;
    // (counted, not asked again: some file systems show a deletion's room only later)
    uint64_t freed = 0;
    while (here.available + freed < room) {
        const size_t i = oldest_entry([&](const entry & e) {
            return (chat != 0 && e.chat_hash == chat) || std::find(undeletable.begin(), undeletable.end(), e.name) != undeletable.end();
        });
        if (i == SIZE_MAX) {
            break;
        }
        const entry e = index[i];
        if (!remove_entry(i, "the drive is almost full, written longest ago")) {
            undeletable.push_back(e.name);
            continue;
        }
        freed += e.file_size + e.kv_bytes;
        if (e.is_chat) {
            uint64_t snaps = 0;
            remove_snaps_of(e.chat_hash, -1, "its chat left for room on the drive", &snaps);
            freed += snaps;
        }
    }
#ifdef __linux__
    if (freed > 0) {   // (btrfs gives the room back with its next commit)
        const int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY);
        if (fd >= 0) {
            syncfs(fd);
            close(fd);
        }
    }
#endif
    return freed > 0;
}

bool server_cache_disk::remove_entry(size_t i, const char * reason) {
    std::error_code ec;
    const auto path = std::filesystem::path(dir) / index[i].name;
    if (std::filesystem::exists(path, ec)) {
        const cd_magic_answer mg = cd_magic(path.string());
        if (mg == CD_MAGIC_UNREADABLE) {
            // cannot tell whether it is ours: a failed delete (the entry stays)
            SRV_WRN("cache-disk: could not delete %s (%s): it cannot be read (%s) - it stays in the index\n", index[i].name.c_str(), reason, strerror(errno));
            return false;
        }
        if (mg == CD_MAGIC_NO) {
            // replaced by a file that is not this tier's since it was indexed: never deleted, only dropped from the index
            SRV_WRN("cache-disk: %s is no longer this tier's file (no magic); dropped from the index, not deleted (%s)\n", index[i].name.c_str(), reason);
            index.erase(index.begin() + i);
            return true;
        }
    }
    std::filesystem::remove(path, ec);   // a file that is already gone counts as deleted
    if (ec) {
        SRV_WRN("cache-disk: could not delete %s (%s): %s - it stays in the index\n", index[i].name.c_str(), reason, ec.message().c_str());
        return false;
    }
    std::filesystem::remove_all(cd_kvs_dir(path.string()), ec);   // (its KV pieces' links; a piece another name holds stays)
    SRV_INF("cache-disk: deleted %s (%.1f MB, %s)\n", index[i].name.c_str(), index[i].file_size/1e6, reason);
    index.erase(index.begin() + i);
    return true;
}

// the files in a folder of KV pieces
static size_t cd_kvs_count(const std::string & folder) {
    std::error_code ec;
    size_t n = 0;
    for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        n++;
    }
    return n;
}

// What a save has left to do once the state is written: see save_end(). Its parts are timed (us), with the kernel's dirty /
// writeback memory before and after, for the slow saves (dirty-page throttling or the file system's writeback?)
struct server_cache_disk::pending {
    entry       e;                 // the index entry it becomes
    FILE *      f = nullptr;       // the temp file, written, not flushed to the drive
    std::string name, tmp, path;
    bool        has_kvs = false;
    size_t      n_kvs   = 0;       // the KV pieces the state names
    uint64_t    total   = 0;
    uint64_t    kv_live = 0;
    std::vector<std::string> contained;
    size_t      n_ckpts = 0, n_disk = 0;
    int64_t     t_start = 0, t_reply = 0;   // the reply's end; how long the save kept the next request waiting
    int64_t     t_copy = 0, t_hash = 0, t_open = 0, t_write = 0, t_fsync = 0, t_evict = 0, t_rename = 0, t_dirsync = 0;
    int64_t     mi_dirty0 = 0, mi_wb0 = 0;

    void log_parts(const char * outcome) const {
        int64_t mi_dirty1 = 0, mi_wb1 = 0;
        cd_meminfo(mi_dirty1, mi_wb1);
        SRV_INF("cache-disk: save parts %s (%s): %.1f MB: state copy %.1f, checksum %.1f, open %.1f, write %.1f; in the background: fsync %.1f, "
                "room %.1f, rename %.1f, dir fsync %.1f ms; Dirty %.1f -> %.1f MB, Writeback %.1f -> %.1f MB\n",
                name.c_str(), outcome, total/1e6, t_copy/1000.0, t_hash/1000.0, t_open/1000.0, t_write/1000.0, t_fsync/1000.0,
                t_evict/1000.0, t_rename/1000.0, t_dirsync/1000.0,
                mi_dirty0/1024.0, mi_dirty1/1024.0, mi_wb0/1024.0, mi_wb1/1024.0);
    }
};

bool server_cache_disk::finish() const {
    if (ending.joinable()) {
        ending.join();
    }
    return ended_ok;
}

// A save's end: the temp file onto the drive, room under the limit, the rename, the index, and the check of what is there now.
// Nothing in the directory is deleted before the new file is complete on the drive
void server_cache_disk::save_end(pending & P) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string kvs_tmp = cd_kvs_dir(P.tmp), kvs_path = cd_kvs_dir(P.path);
    const std::string & name = P.name;

    // 1. complete and on the drive
    int64_t tp = ggml_time_us();
    int err = 0;
#ifndef _WIN32
    if (fsync(fileno(P.f)) != 0) {
        err = errno;
    }
#endif
    if (fclose(P.f) != 0 && err == 0) {
        err = errno;
    }
#ifndef _WIN32
    // the KV pieces it names, too (nothing to do for those already there): after a power cut a named piece is whole
    for (fs::directory_iterator it(kvs_tmp, ec), end; P.has_kvs && !ec && it != end; it.increment(ec)) {
        const int fd = open(it->path().c_str(), O_RDONLY);
        if (fd >= 0) {
            fsync(fd);
            close(fd);
        }
    }
#endif
    P.t_fsync = ggml_time_us() - tp;
    if (err != 0) {
        fs::remove(P.tmp, ec);
        fs::remove_all(kvs_tmp, ec);
        P.log_parts("write failed");
        SRV_ERR("cache-disk: the write of %s failed (%s); nothing was deleted, the reply is unchanged\n", name.c_str(), strerror(err));
        return;
    }

    // 2. room under the limit: the entries of chats that are not pinned go first, then the pinned ones - the one written
    //    longest ago first in each group, whatever its kind (not the file this save replaces, not the prefix entries it
    //    contains - they go after the rename); an entry that cannot be deleted stays
    const auto counted = [&]() {
        uint64_t s = P.kv_live;
        for (const auto & e : index) {
            if (e.name != name && std::find(P.contained.begin(), P.contained.end(), e.name) == P.contained.end()) {
                s += e.file_size + e.kv_bytes;
            }
        }
        return s;
    };
    tp = ggml_time_us();
    std::vector<std::string> undeletable;
    while (counted() + P.total > limit_bytes) {
        const size_t oldest = oldest_entry([&](const entry & e) {
            return e.name == name || std::find(P.contained.begin(), P.contained.end(), e.name) != P.contained.end() ||
                std::find(undeletable.begin(), undeletable.end(), e.name) != undeletable.end() ||
                (P.e.is_chat && e.is_snap && e.chat_hash == P.e.chat_hash);   // This chat's own snapshots (listed, not stored)
        });
        if (oldest == SIZE_MAX) {
            break;
        }
        const std::string oname = index[oldest].name;
        const bool     ochat = index[oldest].is_chat;
        const uint64_t ohash = index[oldest].chat_hash;
        if (!remove_entry(oldest, is_pinned(index[oldest]) ? "size limit, a pinned chat's entry written longest ago (no other is left)" :
                                                              "size limit, written longest ago")) {
            undeletable.push_back(oname);
        } else if (ochat && oname != name) {
            remove_snaps_of(ohash, -1, "its chat left by the size limit");   // a chat's snapshots go with it
        }
    }
    if (counted() + P.total > limit_bytes) {
        fs::remove(P.tmp, ec);
        fs::remove_all(kvs_tmp, ec);
        P.log_parts("no room");
        SRV_WRN("cache-disk: not saved: %.1f MB do not fit under the %.3f GB limit (entries that cannot be deleted)\n", P.total/1e6, limit_bytes/1e9);
        return;
    }

    P.t_evict = ggml_time_us() - tp;

    // 3. the rename makes it visible (replacing a chat's earlier file), then the directory entry is flushed
    tp = ggml_time_us();
    fs::rename(P.tmp, P.path, ec);
    P.t_rename = ggml_time_us() - tp;
    if (ec) {
        const std::string msg = ec.message();
        fs::remove(P.tmp, ec);
        fs::remove_all(kvs_tmp, ec);
        P.log_parts("rename failed");
        SRV_ERR("cache-disk: the rename of %s failed (%s); the temp file is deleted, the reply is unchanged\n", name.c_str(), msg.c_str());
        return;
    }
    fs::remove_all(kvs_path, ec);   // (the entry's earlier pieces: a piece the new state names again keeps its link from kvs_tmp)
    if (P.has_kvs) {
        fs::rename(kvs_tmp, kvs_path, ec);
        if (ec) {
            SRV_WRN("cache-disk: %s's KV pieces could not be put in place (%s): a restore of it reads the chat again\n", name.c_str(),
                    ec.message().c_str());
            fs::remove_all(kvs_tmp, ec);
        }
    }
    tp = ggml_time_us();
    cd_fsync_dir(dir);
    P.t_dirsync = ggml_time_us() - tp;

    for (const auto & cname : P.contained) {
        for (size_t i = 0; i < index.size(); i++) {
            if (index[i].name == cname) {
                remove_entry(i, "contained in the new state");
                break;
            }
        }
    }

    // the check of what is there now: the whole file and every KV piece it names - else find() must not take it, and the chat is
    // saved again at its next reply or at the server's end (saved_whole())
    std::error_code ec_size;
    const uint64_t on_disk = fs::file_size(P.path, ec_size);
    const size_t   kvs_now = P.has_kvs ? cd_kvs_count(kvs_path) : 0;
    const bool     whole   = !ec_size && on_disk == P.total && kvs_now == (P.has_kvs ? P.n_kvs : 0);
    if (!whole) {
        P.e.usable = false;
        P.e.why    = string_format("incomplete after its save (%llu of %llu B, %zu of %zu KV pieces)", (unsigned long long) on_disk,
                (unsigned long long) P.total, kvs_now, P.n_kvs);
        SRV_ERR("cache-disk: %s: %s\n", name.c_str(), P.e.why.c_str());
    }

    // the index: replace this name's entry (a chat's earlier state), or add it
    P.e.kv_bytes = P.has_kvs ? cd_kvs_share(kvs_path) : 0;
    const size_t n_tok   = P.e.n_tokens();
    const bool   is_open = P.e.is_open;
    auto it = std::find_if(index.begin(), index.end(), [&](const entry & x) { return x.name == name; });
    if (it != index.end()) {
        *it = std::move(P.e);
    } else {
        index.push_back(std::move(P.e));
    }

    // only the openings used last stay (the app's rules and the user's skills change them; a thinking level can be a part of them)
    const auto n_openings = [&](bool all) {
        return (size_t) std::count_if(index.begin(), index.end(), [&](const entry & x) { return x.is_open && (all || x.usable); });
    };
    while (is_open && (n_openings(false) > CD_MAX_OPENINGS || n_openings(true) > CD_MAX_OPENINGS_ALL)) {
        const bool all = n_openings(false) <= CD_MAX_OPENINGS;   // (another model's or other settings' count only for the total)
        size_t oldest = SIZE_MAX;
        for (size_t i = 0; i < index.size(); i++) {
            if (index[i].is_open && (all || index[i].usable) && index[i].name != name && (oldest == SIZE_MAX || index[i].t_write < index[oldest].t_write)) {
                oldest = i;
            }
        }
        if (oldest == SIZE_MAX || !remove_entry(oldest, "an opening not used for the longest time")) {
            break;
        }
    }

    SRV_INF("cache-disk: saved %s: %zu tokens, %zu checkpoints (+%zu in snapshot files), %.1f MB; the next request could start after %.1f ms, on the disk after %.1f ms (checksum %.1f ms); %zu entries, %.3f of %.3f GB\n",
            name.c_str(), n_tok, P.n_ckpts, P.n_disk, P.total/1e6, P.t_reply/1000.0, (ggml_time_us() - P.t_start)/1000.0,
            P.t_hash/1000.0, index.size(), total_bytes("")/1e9, limit_bytes/1e9);
    P.log_parts("saved");
    ended_ok = whole;
}

const server_cache_disk::entry * server_cache_disk::chat_entry(const std::string & conv_id, uint64_t lora_hash) const {
    const std::string cname = chat_name(conv_id);
    for (const auto & e : index) {
        if (e.name == cname) {
            return e.usable && e.tokens && e.lora_hash == lora_hash && e.chat_hash == fnv1a(conv_id.data(), conv_id.size()) &&
                   e.chat_check == chat_check_of(conv_id) ? &e : nullptr;
        }
    }
    return nullptr;
}

bool server_cache_disk::saved_whole(const server_prompt & prompt, const std::string & conv_id, uint64_t lora_hash) const {
    finish();
    const entry * e = chat_entry(conv_id, lora_hash);
    std::error_code ec;
    return e && e->n_tokens() == prompt.tokens.size() && e->tokens->get_common_prefix(prompt.tokens) == e->n_tokens() &&
           std::filesystem::file_size(std::filesystem::path(dir) / e->name, ec) == e->file_size && !ec;
}

bool server_cache_disk::saved_longer(const server_prompt & prompt, const std::string & conv_id, uint64_t lora_hash) const {
    finish();
    const entry * e = chat_entry(conv_id, lora_hash);
    return e && e->n_tokens() > prompt.tokens.size() && match(prompt.tokens, *e->tokens).first == prompt.tokens.size();
}

bool server_cache_disk::has_opening(const server_tokens & tokens, size_t n, uint64_t lora_hash) const {
    finish();
    for (const auto & e : index) {
        if (e.is_open && e.usable && e.lora_hash == lora_hash && e.n_tokens() == n && e.tokens->get_common_prefix(tokens) == n) {
            return true;
        }
    }
    return false;
}

void server_cache_disk::openings_used(const server_tokens & tokens) {
    for (auto & e : index) {
        if (e.is_open && e.usable && e.n_tokens() <= tokens.size() && e.tokens->get_common_prefix(tokens) == e.n_tokens()) {
            std::error_code ec;
            e.t_write = cd_now_us();
            std::filesystem::last_write_time(std::filesystem::path(dir) / e.name, std::filesystem::file_time_type::clock::now(), ec);
        }
    }
}

bool server_cache_disk::save(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
                             const std::string & conv_id, uint64_t lora_hash, int64_t t_reply_end_us, bool opening) {
    namespace fs = std::filesystem;
    if (prompt.tokens.size() == 0) {
        return false;
    }
    finish();
    ended_ok = false;

    const bool        is_chat = !opening && !conv_id.empty();
    const std::string name    = is_chat ? chat_name(conv_id) : prefix_name(prompt.tokens, opening);
    const size_t      n_tok   = prompt.tokens.size();
    // the tokens as the file keeps them (format 8: with the media's ids)
    const std::vector<char> packed = prompt.tokens.has_media() ? prompt.tokens.serialize() : std::vector<char>();

    // the RAM tier's rules for prompts without a chat id (server_prompt_cache::alloc): not saved when a saved prefix entry
    // already contains it fully; prefix entries it contains fully are deleted after the write
    std::vector<std::string> contained;
    if (!is_chat && !opening) {
        for (const auto & e : index) {
            if (!e.usable || e.is_chat || e.is_snap || e.is_open || !e.tokens || e.lora_hash != lora_hash) {
                continue;
            }
            const size_t lcp = e.tokens->get_common_prefix(prompt.tokens);
            if (lcp == n_tok) {
                SRV_INF("cache-disk: not saved: %zu tokens are contained in %s\n", n_tok, e.name.c_str());
                return false;
            }
            if (lcp == e.n_tokens() && e.name != name) {
                contained.push_back(e.name);
            }
        }
    }

    // (the main state names the engine's KV pieces instead of holding them: linked into the entry's folder below)
    const size_t size_tgt = llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_KV_FILES);
    const size_t size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
    // 0 is llama.cpp's answer to an internal error: an empty state would restore "successfully" over the slot's old KV
    if (size_tgt == 0 || (ctx_dft && size_dft == 0)) {
        SRV_ERR("cache-disk: not saved: llama.cpp reported an empty %s state (an error while sizing it)\n", size_tgt == 0 ? "main" : "draft");
        return false;
    }

    cd_header h;
    h.version   = packed.empty() ? 7 : 8;
    h.kind      = opening ? 3 : is_chat ? 1 : 0;
    h.cfg       = cfg;
    h.chat_hash  = is_chat ? fnv1a(conv_id.data(), conv_id.size()) : 0;
    h.chat_check = is_chat ? chat_check_of(conv_id) : 0;
    h.lora_hash  = lora_hash;
    h.n_tokens  = n_tok;
    h.next      = prompt.next;
    h.next_at   = prompt.next_at;
    h.next_from = prompt.next_from;

    uint64_t n_header = 0;
    {
        cd_writer cw;   // counts only
        cd_put_header(cw, h);
        n_header = cw.n;
    }
    // A chat's snapshots that are in their own files are not stored again here; their positions are listed
    // Only the ones made for this history (the prefix hash), and the size-limit loop below never deletes them
    const std::vector<int64_t> disk_pos = is_chat && max_snaps > 0 ? snapshot_positions(conv_id, &prompt.tokens) : std::vector<int64_t>();
    std::vector<const common_prompt_checkpoint *> ckpts;
    for (const auto & c : prompt.checkpoints) {
        if (std::find(disk_pos.begin(), disk_pos.end(), c.n_tokens) == disk_pos.end()) {
            ckpts.push_back(&c);
        }
    }
    uint64_t total = n_header + (packed.empty() ? n_tok*sizeof(llama_token) : 8 + packed.size()) + 4;
    for (const auto * c : ckpts) {
        total += 8 + 4 + 4 + 4 + 8 + c->data_tgt.size() + 8 + c->data_dft.size() + 8 + c->data_spec.size();
    }
    total += 4 + 8*disk_pos.size();
    total += 8 + size_tgt + 8 + size_dft + 8 + sizeof(CD_END);
    h.total = total;

    // (the engine's live KV pieces are on the disk already, and a saved state names them: they count, and are never deleted here)
    const uint64_t kv_live = kv_pool_bytes();
    if (total + kv_live > limit_bytes) {
        SRV_WRN("cache-disk: not saved: the state is %.1f MB (+%.1f MB of the chat's KV pieces), over the %.3f GB limit\n", total/1e6,
                kv_live/1e6, limit_bytes/1e9);
        return false;
    }

    // The save's parts, timed (us) - the state copy out of llama.cpp, the checksum, the write (fwrite + fflush, without
    // the checksum), the file's fsync, the close, making room, the rename, the directory's fsync - and the kernel's dirty /
    // writeback memory before and after, for the slow saves (dirty-page throttling or the file system's writeback?)
    int64_t mi_dirty0 = 0, mi_wb0 = 0;
    cd_meminfo(mi_dirty0, mi_wb0);
    // the main and the draft state go into the file a piece at a time while it is written (no buffer of a whole context)
    static const bool mix_ok = cd_mix_stream_check();
    GGML_ASSERT(mix_ok && "cd_mix_stream differs from cd_mix");
    auto pp = std::make_shared<pending>();   // what the save's end needs (save_end)
    pending & P = *pp;
    P.name  = name;
    P.total = total;
    P.mi_dirty0 = mi_dirty0;
    P.mi_wb0    = mi_wb0;

    const std::string path = (fs::path(dir) / name).string();
    const std::string tmp  = path + cd_tmp_suffix();

    // 1. the temp file (owner-only), complete and on the disk, before anything in the directory is deleted
    h.t_write = cd_now_us();
    int64_t tp = ggml_time_us();
    FILE * f = cd_create(tmp);
    const int err_open = errno;   // before the timing calls
    P.t_open = ggml_time_us() - tp;
    tp = ggml_time_us();
    cd_writer w { f, f != nullptr };
    bool size_mismatch = false;
    int err_write = 0;   // the errno of the first step that failed, taken right after it
    if (f) {
        cd_put_header(w, h);
        w.hashing = true;
        if (packed.empty()) {
            llama_tokens ids(n_tok);
            for (size_t i = 0; i < n_tok; i++) {
                ids[i] = prompt.tokens[i];
            }
            w.bytes(ids.data(), n_tok*sizeof(llama_token));   // (one call: the checksum goes over each call's bytes, and it is read as one)
        } else {
            w.put<uint64_t>(packed.size());
            w.bytes(packed.data(), packed.size());
        }
        w.put<uint32_t>((uint32_t) ckpts.size());
        for (const auto * c : ckpts) {
            w.put<int64_t>(c->n_tokens);
            w.put<int32_t>(c->id_task);
            w.put<int32_t>(c->pos_min);
            w.put<int32_t>(c->pos_max);
            w.blob(c->data_tgt);
            w.blob(c->data_dft);
            w.blob(c->data_spec);
        }
        w.put<uint32_t>((uint32_t) disk_pos.size());
        for (const int64_t pos : disk_pos) {
            w.put<int64_t>(pos);
        }
        // the main and the draft state, streamed as blobs (the writer's own time is the file write; the rest of each call is
        // the copy out of the context). An empty blob is a plain blob(): it leaves the checksum as the file format has it
        struct state_sink { cd_writer * w; int64_t t_us; };
        state_sink sink { &w, 0 };
        const auto put_piece = [](const void * data, size_t size, void * ud) -> bool {
            auto * sk = (state_sink *) ud;
            const int64_t t0 = ggml_time_us();
            sk->w->stream_bytes(data, size);
            sk->t_us += ggml_time_us() - t0;
            return sk->w->ok;
        };
        const int64_t t_state0 = ggml_time_us();
        const auto put_state = [&](llama_context * ctx, size_t size, const char * what) {
            if (size == 0) {
                w.blob(std::vector<uint8_t>());
                return;
            }
            w.stream_begin(size);
            const size_t got = llama_state_seq_get_data_cb(ctx, id_slot, ctx == ctx_tgt ? LLAMA_STATE_SEQ_FLAGS_KV_FILES :
                                                           LLAMA_STATE_SEQ_FLAGS_NONE, put_piece, &sink, CD_STATE_PIECE);
            w.stream_end();
            if (w.ok && got != size) {
                SRV_ERR("cache-disk: the %s state could not be read from the context (%zu of %zu B)\n", what, got, size);
                w.ok = false;
            }
        };
        put_state(ctx_tgt, size_tgt, "main");
        put_state(ctx_dft, ctx_dft ? size_dft : 0, "draft");
        const int64_t t_main_copy = ggml_time_us() - t_state0 - sink.t_us;
        P.t_copy = t_main_copy;
        w.hashing = false;
        w.put<uint64_t>(w.hash);
        w.bytes(CD_END, sizeof(CD_END));
        if (!w.ok && err_write == 0) {
            err_write = errno;   // an fwrite failed
        }
        size_mismatch = w.ok && w.n != total;
        w.ok = w.ok && !size_mismatch;
        if (w.ok && fflush(f) != 0) {
            err_write = errno;
            w.ok = false;
        }
        P.t_write = ggml_time_us() - tp - w.t_hash_us - t_main_copy;
    }
    std::error_code ec;
    // the KV pieces the state names, kept by links in the entry's folder (made under the temp name, renamed with the entry; no
    // folder when the engine has no KV store)
    P.tmp = tmp;
    P.path = path;
    P.has_kvs = w.ok && llama_state_seq_kv_link(ctx_tgt, id_slot, cd_kvs_dir(tmp).c_str());
    if (P.has_kvs) {
        P.n_kvs = cd_kvs_count(cd_kvs_dir(tmp));
    } else {
        fs::remove_all(cd_kvs_dir(tmp), ec);
    }
    P.t_hash = w.t_hash_us;
    if (!w.ok) {
        if (f) {
            fclose(f);
            fs::remove(tmp, ec);   // only a temp file this save created (one found at that name is another writer's)
            P.log_parts("write failed");
        }
        SRV_ERR("cache-disk: the write of %s failed (%s); nothing was deleted, the reply is unchanged\n", name.c_str(),
                size_mismatch ? "internal error: the bytes written differ from the computed size" : strerror(!f ? err_open : err_write));
        ended_ok = false;
        return false;
    }

    entry & e = P.e;
    e.name       = name;
    e.is_chat    = is_chat;
    e.is_open    = opening;
    e.chat_hash  = h.chat_hash;
    e.chat_check = h.chat_check;
    e.lora_hash  = lora_hash;
    e.file_size  = total;
    e.t_write    = h.t_write;
    e.usable     = true;
    e.resumes_from = prompt.resumes_from();
    e.tokens     = std::make_shared<const server_tokens>(prompt.tokens.clone());
    P.f         = f;
    P.kv_live   = kv_live;
    P.contained = std::move(contained);
    P.n_ckpts   = ckpts.size();
    P.n_disk    = disk_pos.size();
    P.t_start   = t_reply_end_us;
    P.t_reply   = ggml_time_us() - t_reply_end_us;

    // The rest - the flush to the drive above all, most of a save's time - needs nothing of the context
    ended_ok = false;
    try {
        ending = std::thread([this, pp]() { save_end(*pp); });
    } catch (const std::system_error &) {
        save_end(P);   // (no thread to be had)
    }
    return true;
}

server_cache_disk::pick server_cache_disk::find(const server_prompt & slot_prompt, const server_tokens & tokens_new,
                                                const std::string & conv_id, uint64_t lora_hash, bool chat_only) {
    pick pk;
    if (tokens_new.size() == 0) {
        return pk;
    }
    finish();

    const auto serves = [&](const std::pair<size_t, size_t> & m, size_t n_mem, int resumes_from) {
        return server_state_serves(m, n_mem, tokens_new.size(), can_cut, resumes_from);
    };

    // the slot's own content is the base, as in server_prompt_cache::load
    const auto   m_slot   = match(slot_prompt.tokens, tokens_new);
    const size_t lcp_base = serves(m_slot, slot_prompt.tokens.size(), slot_prompt.resumes_from());
    float f_keep_best = lcp_base > 0 ? float(m_slot.first) / slot_prompt.tokens.size() : -1.0f;
    float f_sim_best  = float(lcp_base) / tokens_new.size();

    // 1. by chat id: its own entry, when it shares more of the request than the slot holds and >= 25 % of its own tokens
    //    (the RAM tier's f_keep floor: a chat edited near its start does not read a large state for a few tokens)
    if (!conv_id.empty()) {
        const std::string cname = chat_name(conv_id);
        for (size_t i = 0; i < index.size(); i++) {
            const auto & e = index[i];
            if (e.name != cname) {
                continue;
            }
            if (!e.usable) {
                SRV_WRN("cache-disk: refused %s: %s (left in place; the chat re-reads)\n", cname.c_str(), e.why.c_str());
            } else if (e.chat_hash != fnv1a(conv_id.data(), conv_id.size()) || e.chat_check != chat_check_of(conv_id)) {
                SRV_WRN("cache-disk: refused %s: it holds another chat id's state (hash collision; left in place)\n", cname.c_str());
            } else if (e.lora_hash != lora_hash) {
                SRV_INF("cache-disk: not used %s: saved with another LoRA set\n", cname.c_str());
            } else {
                const auto   m    = match(*e.tokens, tokens_new);
                const size_t have = e.n_tokens();
                // Below 25 %, also when one of the chat's disk snapshots lies inside the shared part (an edited older
                // message): a snapshot holds only the state that cannot be cut back, the chat file brings the rest up to it
                const bool snap = m.second > lcp_base && 4*m.first < have && max_snaps > 0 && m.second >= 2 &&
                        find_snapshot(conv_id, lora_hash, 0, (int32_t) std::min<size_t>(m.second, tokens_new.size() - 1) - 1,
                              std::max<int32_t>(0, (int32_t) m.second - n_swa), tokens_new) != SIZE_MAX;   // The server's own threshold
                const size_t lcp = snap ? m.second : serves(m, have, e.resumes_from);
                if (lcp > lcp_base && (4*m.first >= have || snap)) {
                    pk.i   = i;
                    pk.lcp = lcp;
                    pk.how = snap ? "chat id, for a disk snapshot inside the shared part" : "chat id";
                    return pk;
                }
            }
            break;
        }
    }

    // 2. the longest opening the request begins with (a chat's first message, or a chat whose own state does not serve it)
    size_t best = lcp_base;
    for (size_t i = 0; i < index.size(); i++) {
        const auto & e = index[i];
        if (!e.is_open || !e.usable || e.lora_hash != lora_hash) {
            continue;
        }
        const auto m = match(*e.tokens, tokens_new);
        if (m.first == e.n_tokens() && m.second > best) {
            best   = m.second;
            pk.i   = i;
            pk.lcp = m.second;
            pk.how = "the shared opening";
        }
    }
    if (pk.ok() || chat_only) {
        return pk;
    }

    // 3. by longest beginning: the RAM tier's choice rule over the prefix entries (f_keep >= 0.25, better f_keep and f_sim)
    for (size_t i = 0; i < index.size(); i++) {
        const auto & e = index[i];
        if (!e.usable || e.kind() != 0 || e.n_tokens() == 0 || e.lora_hash != lora_hash) {
            continue;
        }
        const auto   m   = match(*e.tokens, tokens_new);
        const size_t lcp = serves(m, e.n_tokens(), -1);
        const float f_keep_cur = lcp > 0 ? float(m.first) / e.n_tokens() : 0.0f;
        const float f_sim_cur  = float(lcp) / tokens_new.size();
        if (f_keep_cur < 0.25f) {
            continue;
        }
        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            pk.i   = i;
            pk.lcp = lcp;
            pk.how = "longest beginning";
        }
    }
    return pk;
}

server_cache_disk::restore_result server_cache_disk::restore(const pick & pk, server_prompt & prompt, const server_tokens & tokens_new,
                                                             llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
                                                             const std::string & conv_id) {
    finish();
    const int64_t t0 = ggml_time_us();
    entry & e = index[pk.i];
    const std::string path = (std::filesystem::path(dir) / e.name).string();

    // the header and the checkpoints are read and checked before the slot is touched, so a bad header is refused without
    // harm; every length is bounded by the bytes left in the file and by --cache-disk-gb, and an allocation failure is a
    // refusal, never a crash. The main state (the largest part: a whole context) goes into the slot a piece at a time as it
    // is read, with no buffer of its size; its checksum is known only at the file's end, so a damaged main state is found
    // after the slot was written (RESTORE_FAILED: the caller clears the slot and the request re-reads). The checkpoints are
    // std::vector<uint8_t> (the server's own type), which a resize zero-fills
    static const bool mix_ok = cd_mix_stream_check();
    GGML_ASSERT(mix_ok && "cd_mix_stream differs from cd_mix");
    server_prompt                  p_new;
    uint64_t                       main_len = 0;
    bool                           touched  = false;   // the slot's memory was written
    bool                           main_loaded = false;
    bool                           drft_ok     = false;   // the draft state, as the server's draft context needs it
    uint64_t                       drft_len    = 0;
    server_tokens                  toks;
    bool ok        = false;
    bool transient = false;   // cannot open / replaced between the size and the open: tried again at the next lookup
    std::string why;
    int64_t t_hash_us = 0;
    uint32_t n_disk_listed = 0;
    FILE * f = nullptr;
    try {
        std::error_code ec;
        const uint64_t fsize = std::filesystem::file_size(path, ec);
        f = ec ? nullptr : fopen(path.c_str(), "rb");
        if (!f) {
            why       = "cannot open";
            transient = true;
        } else if (fsize > limit_bytes) {
            why = string_format("%.1f MB, larger than the %.3f GB limit", fsize/1e6, limit_bytes/1e9);
        } else {
            cd_reader r { f, fsize };
            cd_header h;
            const bool hdr = cd_get_header(r, h);
            p_new.next      = h.next;   // a cut reply's kept next word goes with the state (server_prompt::next)
            p_new.next_at   = h.next_at;
            p_new.next_from = h.next_from;
            if (hdr && cd_version_ok(h.version) && h.total != fsize) {
                why       = "its size changed since it was indexed (replaced or being written)";
                transient = true;
            } else if (!hdr || !cd_version_ok(h.version) || !(h.cfg == cfg) || !cfg.fits(h.n_tokens) || h.kind != e.kind() ||
                       h.lora_hash != e.lora_hash ||
                       (e.is_chat && (h.chat_hash != fnv1a(conv_id.data(), conv_id.size()) || h.chat_check != chat_check_of(conv_id)))) {
                why = "the header no longer matches (changed on disk, another chat or other settings)";
            } else {
                // The header passed - the slot's own snapshots go now, before the file's buffers are
                // allocated (so they and the file's snapshots / main state are never in RAM together, the engine's plan counts
                // max(snapshots, restore buffer)); a header refusal above keeps them
                if (!prompt.checkpoints.empty()) {
                    size_t n_b = 0;
                    for (const auto & c : prompt.checkpoints) {
                        n_b += c.size();
                    }
                    SRV_INF("cache-disk: slot %d: freed the slot's %zu snapshot(s) (%.1f MiB) before reading %s\n",
                            id_slot, prompt.checkpoints.size(), n_b/1024.0/1024.0, e.name.c_str());
                    prompt.checkpoints.clear();
                }
                r.hashing = true;
                toks = cd_get_tokens(r, h, tokens_new.has_mtmd);   // (has_mtmd as the request has it, as the RAM tier's clone() keeps it)
                uint32_t n_ckpt = 0;
                r.get(n_ckpt);
                if (r.ok && n_ckpt > r.left() / CD_CKPT_MIN_BYTES) {
                    r.ok = false;
                }
                for (uint32_t i = 0; r.ok && i < n_ckpt; i++) {
                    common_prompt_checkpoint c;
                    int32_t id_task = 0, pos_min = 0, pos_max = 0;
                    r.get(c.n_tokens); r.get(id_task); r.get(pos_min); r.get(pos_max);
                    c.id_task = -1;   // the task that made it is gone (as a file restore: no task owns it)
                    c.pos_min = pos_min; c.pos_max = pos_max;
                    r.blob(c.data_tgt); r.blob(c.data_dft); r.blob(c.data_spec);
                    p_new.checkpoints.push_back(std::move(c));
                }
                // The chat's snapshot positions kept in their own files (the index has them; listed here)
                uint32_t n_disk = 0;
                r.get(n_disk);
                if (r.ok && n_disk > r.left() / 8) {
                    r.ok = false;
                }
                for (uint32_t i = 0; r.ok && i < n_disk; i++) {
                    int64_t pos = 0;
                    r.get(pos);
                    n_disk_listed++;
                }
                r.get(main_len);
                if (r.ok && (main_len > r.left() || (sizeof(size_t) < 8 && main_len > SIZE_MAX))) {
                    r.ok = false;
                }
                // a state blob of len bytes into ctx's slot sequence, a piece at a time as it is read
                struct state_src { cd_reader * r; uint64_t left; };
                const auto get_piece = [](void * dst, size_t size, void * ud) -> bool {
                    auto * ms = (state_src *) ud;
                    if (size > ms->left) {
                        return false;   // the state asks for more than its blob holds
                    }
                    ms->left -= size;
                    return ms->r->stream_bytes(dst, size);
                };
                const auto load_state = [&](llama_context * ctx, uint64_t len) {
                    state_src src { &r, len };
                    touched = true;
                    r.stream_begin(len);
                    const size_t got = llama_state_seq_set_data_cb(ctx, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE, get_piece, &src, CD_STATE_PIECE);
                    const bool loaded = got == len && src.left == 0;
                    if (!loaded) {
                        r.ok = false;   // the reader stands inside the blob: the rest of the file cannot be read in step
                    }
                    r.stream_end();
                    return loaded;
                };
                if (r.ok && main_len > 0) {
                    // the KV pieces the state names, from the entry's folder (links or copies) into the engine's own
                    std::error_code ec_kv;
                    if (std::filesystem::is_directory(cd_kvs_dir(path), ec_kv)) {
                        llama_state_kv_adopt(ctx_tgt, cd_kvs_dir(path).c_str());
                    }
                    main_loaded = load_state(ctx_tgt, main_len);
                }
                r.get(drft_len);
                if (r.ok && drft_len > r.left()) {
                    r.ok = false;
                }
                if (r.ok && drft_len > 0 && ctx_dft) {
                    drft_ok = load_state(ctx_dft, drft_len);
                } else if (r.ok && drft_len > 0) {
                    r.ok = false;   // a draft state this server has no context for (the header's settings normally refuse it first)
                } else {
                    drft_ok = !ctx_dft;
                }
                r.hashing = false;
                t_hash_us = r.t_hash_us;
                uint64_t sum = 0;
                r.get(sum);
                char end[8];
                r.bytes(end, sizeof(end));
                if (touched && (!main_loaded || (drft_len > 0 && ctx_dft && !drft_ok))) {
                    why = "the state did not load into the slot (damaged, or another engine's layout)";
                } else if (!r.ok || r.pos != fsize || memcmp(end, CD_END, sizeof(end)) != 0) {
                    why = "truncated or damaged contents";
                } else if (sum != r.hash) {
                    why = "checksum mismatch (the file was damaged or changed)";
                } else if (main_len == 0) {
                    why = "an empty main state";   // set_data(.., 0) would "succeed" over the slot's old KV
                } else if (drft_len > 0 && !ctx_dft) {
                    why = "it holds a draft state but this server has no draft context";
                } else if (drft_len == 0 && ctx_dft) {
                    why = "this server has a draft context but the file holds no draft state";
                } else {
                    ok = true;
                }
            }
        }
    } catch (const std::exception & ex) {
        ok  = false;
        why = std::string("cannot be read: ") + ex.what();
    }
    if (f) {
        fclose(f);
    }
    if (!ok) {
        if (!transient) {
            e.usable = false;
            e.why    = why;
        }
        SRV_WRN("cache-disk: refused %s: %s (left in place; %sthe request re-reads)\n", e.name.c_str(), why.c_str(),
                transient ? "its index entry is checked again; " : touched ? "the slot is cleared, " : "");
        if (transient) {
            // a file that is gone leaves the index; one that changed (e.g. replaced) is read again from its header, so a
            // stale entry cannot keep winning the lookup
            std::error_code ec2;
            const std::string ename = e.name;
            const size_t ei = pk.i;
            if (!std::filesystem::exists(path, ec2) && !ec2) {
                SRV_INF("cache-disk: %s is gone; dropped from the index\n", ename.c_str());
                index.erase(index.begin() + ei);
            } else {
                entry fresh;
                fresh.name      = ename;
                fresh.is_chat   = e.is_chat;
                fresh.is_open   = e.is_open;
                fresh.file_size = std::filesystem::file_size(path, ec2);
                if (ec2) {
                    fresh.file_size = 0;
                }
                fresh.t_write   = e.t_write;
                fresh.usable    = !ec2 && read_header(path, fresh, true);
                if (!fresh.usable) {
                    SRV_WRN("cache-disk: %s: %s (left in place; it leaves by the size limit)\n", ename.c_str(), fresh.why.c_str());
                }
                index[ei] = std::move(fresh);
            }
        }
        return touched ? RESTORE_FAILED : RESTORE_REFUSED;
    }

    // the RAM tier's restore (server_prompt_cache::load): the state into the slot's sequence, then the prompt
    try {
        // (the main and the draft state are in the slot already, read with the file)
        const size_t n_tok = toks.size();
        p_new.tokens = std::move(toks);
        prompt = std::move(p_new);
        if (e.is_open) {
            openings_used(prompt.tokens);
        }

        SRV_INF("cache-disk: restored %s by %s: %zu tokens (%zu shared with the request of %zu), %zu checkpoints (+%u in snapshot files), %.1f MB in %.1f ms (checksum %.1f ms)\n",
                e.name.c_str(), pk.how, n_tok, pk.lcp, tokens_new.size(), prompt.checkpoints.size(), n_disk_listed, e.file_size/1e6,
                (ggml_time_us() - t0)/1000.0, t_hash_us/1000.0);
    } catch (const std::exception & ex) {
        SRV_ERR("cache-disk: failed to restore %s (%s); the slot is cleared, the request re-reads\n", e.name.c_str(), ex.what());
        return RESTORE_FAILED;
    }
    return RESTORE_DONE;
}

int64_t server_cache_disk::erase_chat(const std::string & conv_id, const char * why) {
    finish();
    namespace fs = std::filesystem;
    const std::string cname = chat_name(conv_id);
    // The chat's snapshot files first (counted in the bytes deleted)
    uint64_t snap_bytes = 0;
    remove_snaps_of(fnv1a(conv_id.data(), conv_id.size()), -1, why, &snap_bytes);
    for (size_t i = 0; i < index.size(); i++) {
        if (index[i].name == cname) {
            const int64_t size = (int64_t) index[i].file_size;
            return remove_entry(i, why) ? size + (int64_t) snap_bytes : -1;
        }
    }
    if (snap_bytes > 0) {
        return (int64_t) snap_bytes;   // the chat file itself was not there
    }
    // not in the index (e.g. written by another server sharing the directory): deleted when it carries this tier's magic
    const std::string path = (fs::path(dir) / cname).string();
    std::error_code ec;
    const cd_magic_answer mg = fs::is_regular_file(path, ec) ? cd_magic(path) : CD_MAGIC_NO;
    if (mg == CD_MAGIC_UNREADABLE) {
        SRV_WRN("cache-disk: could not delete %s: it cannot be read (%s)\n", cname.c_str(), strerror(errno));
        return -1;
    }
    if (mg == CD_MAGIC_YES) {
        uint64_t size = fs::file_size(path, ec);
        if (ec) {
            size = 0;   // unknown; the delete below decides the answer
        }
        fs::remove(path, ec);
        if (ec) {
            SRV_WRN("cache-disk: could not delete %s: %s\n", cname.c_str(), ec.message().c_str());
            return -1;
        }
        fs::remove_all(cd_kvs_dir(path), ec);
        SRV_INF("cache-disk: deleted %s (%.1f MB, %s; not in this server's index)\n", cname.c_str(), size/1e6, why);
        return (int64_t) size;
    }
    return 0;
}

std::pair<size_t, uint64_t> server_cache_disk::clear() {
    finish();
    namespace fs = std::filesystem;
    size_t   n_files = 0;
    uint64_t n_bytes = 0;
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    for (; !ec && it != fs::directory_iterator(); it.increment(ec)) {
        std::error_code ec2;
        if (!it->is_regular_file(ec2)) {
            continue;
        }
        const std::string name = it->path().filename().string();
        if (!cd_is_entry_name(name)) {
            continue;   // never another file
        }
        const cd_magic_answer mg = cd_magic(it->path().string());
        if (mg == CD_MAGIC_UNREADABLE) {
            SRV_WRN("cache-disk: clear: could not delete %s: it cannot be read (%s)\n", name.c_str(), strerror(errno));
            continue;
        }
        if (mg == CD_MAGIC_NO) {
            continue;   // never another file
        }
        uint64_t size = it->file_size(ec2);
        if (ec2) {
            size = 0;   // unknown: not counted
        }
        fs::remove(it->path(), ec2);
        if (ec2) {
            SRV_WRN("cache-disk: clear: could not delete %s: %s\n", name.c_str(), ec2.message().c_str());
            continue;
        }
        fs::remove_all(cd_kvs_dir(it->path().string()), ec2);
        n_files++;
        n_bytes += size;
        index.erase(std::remove_if(index.begin(), index.end(), [&](const entry & e) { return e.name == name; }), index.end());
    }
    if (ec) {
        SRV_WRN("cache-disk: clear: listing '%s' stopped early: %s\n", dir.c_str(), ec.message().c_str());
    }
    // entries whose files are gone (deleted by someone else) leave the index too
    index.erase(std::remove_if(index.begin(), index.end(), [&](const entry & e) {
        std::error_code ec3;
        return !fs::exists(fs::path(dir) / e.name, ec3);
    }), index.end());
    SRV_INF("cache-disk: cleared: %zu files, %.1f MB deleted; %zu entries left in the index\n", n_files, n_bytes/1e6, index.size());
    return { n_files, n_bytes };
}

// Writes `tmp` as a copy of the entry file `src` for another chat: the header with the new chat id and write time, then the rest
// of the file as it is (the checksum covers only what follows the header, and nothing there holds a chat id). 0 = written (and
// flushed to the disk), else an errno; the temp file is removed on a failure
static int cd_copy_for_chat(const std::string & src, const std::string & tmp, uint64_t chat_hash, uint64_t chat_check,
                            int64_t t_write, uint64_t size) {
    FILE * in = fopen(src.c_str(), "rb");
    if (!in) {
        return errno ? errno : EIO;
    }
    int err = 0;
    bool created = false;
    cd_reader r { in, size };
    cd_header h;
    if (!cd_get_header(r, h) || !cd_version_ok(h.version) || h.total != size) {
        err = EINVAL;   // not a file of this tier, or not the size the index knows
    } else {
        FILE * out = cd_create(tmp);
        if (!out) {
            err = errno ? errno : EIO;
        } else {
            created = true;
            h.chat_hash  = chat_hash;
            h.chat_check = chat_check;
            h.t_write    = t_write;
            cd_writer w { out, true };
            cd_put_header(w, h);
            if (!w.ok) {
                err = errno ? errno : EIO;
            } else if (w.n != r.pos) {
                err = EINVAL;   // the header would change its size
            }
            std::vector<char> buf(4u << 20);
            while (!err && r.left() > 0) {
                const size_t want = (size_t) std::min<uint64_t>(buf.size(), r.left());
                const size_t got  = fread(buf.data(), 1, want, in);
                if (got == 0) {
                    err = EIO;   // the file is shorter than its size
                } else if (fwrite(buf.data(), 1, got, out) != got) {
                    err = errno ? errno : EIO;
                }
                r.pos += got;
            }
            if (!err && fflush(out) != 0) {
                err = errno ? errno : EIO;
            }
#ifndef _WIN32
            if (!err && fsync(fileno(out)) != 0) {
                err = errno ? errno : EIO;
            }
#endif
            if (fclose(out) != 0 && !err) {
                err = errno ? errno : EIO;
            }
        }
    }
    fclose(in);
    if (err && created) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }
    return err;
}

server_cache_disk::fork_result server_cache_disk::fork_chat(const std::string & from, const std::string & to) {
    finish();
    namespace fs = std::filesystem;
    fork_result res;
    const uint64_t hash_from  = fnv1a(from.data(), from.size());
    const uint64_t check_from = chat_check_of(from);
    const uint64_t hash_to    = fnv1a(to.data(), to.size());
    const uint64_t check_to   = chat_check_of(to);
    const std::string to_state = chat_name(to);
    const std::string lf = cd_hex(hash_from), lt = cd_hex(hash_to);   // the log names chats by their hash, never by their id

    // what there is to copy: the chat's state first, then its snapshots, the newest first, at most --cache-disk-checkpoints
    std::vector<entry> src;
    for (const auto & e : index) {
        if (e.usable && (e.is_chat || e.is_snap) && e.chat_hash == hash_from && e.chat_check == check_from) {
            src.push_back(e);
        }
    }
    if (src.empty()) {
        return res;
    }
    res.found = true;
    if (hash_from == hash_to) {
        SRV_WRN("cache-disk: fork %s -> %s: both ids have the same hash; nothing copied\n", lf.c_str(), lt.c_str());
        res.failed = true;
        return res;
    }
    std::sort(src.begin(), src.end(), [](const entry & a, const entry & b) {
        return a.is_chat != b.is_chat ? a.is_chat : a.snap_n_tokens > b.snap_n_tokens;
    });
    std::vector<entry> todo;
    size_t n_snaps = 0;
    for (auto & e : src) {
        if (e.is_snap && ++n_snaps > (size_t) std::max(max_snaps, 0)) {
            res.skipped++;
            continue;
        }
        todo.push_back(std::move(e));
    }

    const auto is_to   = [&](const entry & e) { return e.chat_hash == hash_to || e.name == to_state; };   // replaced
    const auto is_from = [&](const entry & e) { return e.chat_hash == hash_from; };                       // never deleted here
    const auto counted = [&]() {   // the entries that stay when `to`'s own are replaced
        uint64_t s = 0;
        for (const auto & e : index) {
            if (!is_to(e)) {
                s += e.file_size + e.kv_bytes;
            }
        }
        return s;
    };

    // 1. each copy is written to a temp file, then room is made under the size limit as a save does it (the oldest entry of a
    //    chat that is not pinned first, then of a pinned chat; never `from`'s, never `to`'s); `to` is not touched yet
    struct staged {
        entry       e;
        std::string tmp;
        std::string path;
    };
    std::vector<staged> st;
    uint64_t staged_bytes = 0;
    std::vector<std::string> undeletable;
    std::error_code ec;
    for (auto & s : todo) {
        if (staged_bytes + s.file_size > limit_bytes) {
            SRV_WRN("cache-disk: fork %s -> %s: %s (%.1f MB) not copied: it does not fit under the %.3f GB limit\n", lf.c_str(), lt.c_str(),
                    s.name.c_str(), s.file_size/1e6, limit_bytes/1e9);
            res.skipped++;
            continue;
        }
        const std::string name = s.is_chat ? to_state : snap_name(to, s.snap_n_tokens);
        const std::string path = (fs::path(dir) / name).string();
        const std::string tmp  = path + cd_tmp_suffix();
        const int64_t t_write  = cd_now_us();
        const int err = cd_copy_for_chat((fs::path(dir) / s.name).string(), tmp, hash_to, check_to, t_write, s.file_size);
        if (err) {
            SRV_WRN("cache-disk: fork %s -> %s: %s not copied (%s)\n", lf.c_str(), lt.c_str(), s.name.c_str(), strerror(err));
            res.skipped++;
            continue;
        }
        // its KV pieces by links in the copy's folder (no copy of their bytes where links work)
        const std::string kvs_src = cd_kvs_dir((fs::path(dir) / s.name).string());
        if (fs::is_directory(kvs_src, ec) && !cd_kvs_link_all(kvs_src, cd_kvs_dir(tmp))) {
            SRV_WRN("cache-disk: fork %s -> %s: %s's KV pieces not all linked: a restore of the copy reads the chat again\n",
                    lf.c_str(), lt.c_str(), s.name.c_str());
        }
        while (counted() + staged_bytes + s.file_size > limit_bytes) {
            size_t oldest = SIZE_MAX;
            for (size_t i = 0; i < index.size(); i++) {
                const auto & e = index[i];
                if (is_to(e) || is_from(e) || std::find(undeletable.begin(), undeletable.end(), e.name) != undeletable.end()) {
                    continue;
                }
                if (oldest == SIZE_MAX || evicts_before(e, index[oldest])) {
                    oldest = i;
                }
            }
            if (oldest == SIZE_MAX) {
                break;
            }
            const std::string oname = index[oldest].name;
            const bool     ochat = index[oldest].is_chat;
            const uint64_t ohash = index[oldest].chat_hash;
            if (!remove_entry(oldest, is_pinned(index[oldest]) ? "size limit, a pinned chat's entry written longest ago (no other is left)" :
                                                                  "size limit, written longest ago")) {
                undeletable.push_back(oname);
            } else if (ochat) {
                remove_snaps_of(ohash, -1, "its chat left by the size limit");
            }
        }
        if (counted() + staged_bytes + s.file_size > limit_bytes) {
            fs::remove(tmp, ec);
            fs::remove_all(cd_kvs_dir(tmp), ec);
            SRV_WRN("cache-disk: fork %s -> %s: %s (%.1f MB) not copied: no room under the %.3f GB limit (the rest cannot be deleted)\n",
                    lf.c_str(), lt.c_str(), s.name.c_str(), s.file_size/1e6, limit_bytes/1e9);
            res.skipped++;
            continue;
        }
        staged_bytes += s.file_size;
        s.name = name;
        s.chat_hash  = hash_to;
        s.chat_check = check_to;
        s.t_write    = t_write;
        st.push_back({ std::move(s), tmp, path });
    }
    if (st.empty()) {
        res.failed = true;
        return res;
    }

    // 2. `to`'s own files go (replaced, not merged), then the copies are renamed into place
    const int64_t n_old = erase_chat(to, "replaced by POST /cache-disk/fork");
    if (n_old < 0) {
        for (const auto & s : st) {
            fs::remove(s.tmp, ec);
            fs::remove_all(cd_kvs_dir(s.tmp), ec);
        }
        res.failed = true;
        res.replace_failed = true;
        return res;
    }
    res.replaced_bytes = (uint64_t) n_old;
    for (auto & s : st) {
        fs::rename(s.tmp, s.path, ec);
        if (ec) {
            SRV_ERR("cache-disk: fork %s -> %s: the rename of %s failed (%s); not copied\n", lf.c_str(), lt.c_str(), s.e.name.c_str(), ec.message().c_str());
            fs::remove(s.tmp, ec);
            fs::remove_all(cd_kvs_dir(s.tmp), ec);
            res.skipped++;
            continue;
        }
        if (fs::is_directory(cd_kvs_dir(s.tmp), ec)) {
            fs::remove_all(cd_kvs_dir(s.path), ec);
            fs::rename(cd_kvs_dir(s.tmp), cd_kvs_dir(s.path), ec);
            s.e.kv_bytes = ec ? 0 : cd_kvs_share(cd_kvs_dir(s.path));
        } else {
            s.e.kv_bytes = 0;
        }
        index.erase(std::remove_if(index.begin(), index.end(), [&](const entry & x) { return x.name == s.e.name; }), index.end());
        res.bytes += s.e.file_size;
        if (s.e.is_chat) {
            res.state = true;
        } else {
            res.snapshots++;
        }
        index.push_back(std::move(s.e));
    }
    cd_fsync_dir(dir);
    if (res.bytes == 0) {
        res.failed = true;
        return res;
    }
    SRV_INF("cache-disk: fork %s -> %s: %s%zu snapshots, %.1f MB copied, %zu not copied, %.1f MB of the target's files replaced; %zu entries, %.3f of %.3f GB\n",
            lf.c_str(), lt.c_str(), res.state ? "state + " : "", res.snapshots, res.bytes/1e6, res.skipped, res.replaced_bytes/1e6,
            index.size(), total_bytes("")/1e9, limit_bytes/1e9);
    return res;
}

//
// A chat's "start of message" snapshots in their own files
//

size_t server_cache_disk::remove_snaps_of(uint64_t chat_hash, int64_t newer_than, const char * reason, uint64_t * bytes) {
    namespace fs = std::filesystem;
    size_t n = 0;
    for (size_t i = 0; i < index.size();) {
        const auto & e = index[i];
        if (e.is_snap && e.chat_hash == chat_hash && e.snap_n_tokens > newer_than) {
            const uint64_t sz = e.file_size;
            if (remove_entry(i, reason)) {
                n++;
                if (bytes) {
                    *bytes += sz;
                }
                continue;
            }
        }
        i++;
    }
    // files of that chat another server wrote (not in this index): the name and the magic decide
    if (newer_than < 0) {
        const std::string pfx = "snap-" + cd_hex(chat_hash) + "-";
        std::error_code ec;
        fs::directory_iterator it(dir, ec);
        for (; !ec && it != fs::directory_iterator(); it.increment(ec)) {
            const std::string fname = it->path().filename().string();
            std::error_code ec2;
            if (fname.rfind(pfx, 0) == 0 && cd_is_entry_name(fname) && it->is_regular_file(ec2) && cd_magic(it->path().string()) == CD_MAGIC_YES) {
                const uint64_t sz = it->file_size(ec2);
                fs::remove(it->path(), ec2);
                if (!ec2) {
                    n++;
                    if (bytes) {
                        *bytes += sz;
                    }
                    SRV_INF("cache-disk: deleted %s (%s; not in this server's index)\n", fname.c_str(), reason);
                }
            }
        }
    }
    return n;
}

std::vector<int64_t> server_cache_disk::snapshot_positions(const std::string & conv_id, const server_tokens * tokens) const {
    finish();
    std::vector<int64_t> pos;
    const uint64_t h = fnv1a(conv_id.data(), conv_id.size());
    for (const auto & e : index) {
        if (e.is_snap && e.usable && e.chat_hash == h &&
            (!tokens || (e.snap_n_tokens <= (int64_t) tokens->size() && prefix_hash(*tokens, e.snap_n_tokens) == e.snap_prefix))) {
            pos.push_back(e.snap_n_tokens);
        }
    }
    std::sort(pos.begin(), pos.end());
    return pos;
}

bool server_cache_disk::write_snapshot(const common_prompt_checkpoint & c, const server_tokens & tokens, const std::string & conv_id,
                                       uint64_t lora_hash, bool * fresh) {
    finish();
    namespace fs = std::filesystem;
    if (fresh) {
        *fresh = false;
    }
    if (max_snaps <= 0 || conv_id.empty()) {
        return false;
    }
    for (int64_t i = 0; i < c.n_tokens && i < (int64_t) tokens.size(); i++) {
        if (tokens[i] == LLAMA_TOKEN_NULL) {
            return false;   // media before it: only text states are kept on disk
        }
    }
    const int64_t t0 = ggml_time_us();
    const std::string name   = snap_name(conv_id, c.n_tokens);
    const uint64_t    prefix = prefix_hash(tokens, c.n_tokens);
    for (auto & e : index) {
        if (e.name == name && e.usable && e.snap_prefix == prefix && e.lora_hash == lora_hash) {
            // already on the disk (e.g. the same message answered again); another history's file is replaced.
            // used again, so its age for the size limit starts again (the index, and the file's time for the next start-up)
            e.t_write = cd_now_us();
            std::error_code ec;
            fs::last_write_time(fs::path(dir) / name, fs::file_time_type::clock::now(), ec);
            return true;
        }
    }

    cd_header h;
    h.version    = CD_VERSION;
    h.kind       = 2;
    h.cfg        = cfg;
    h.chat_hash  = fnv1a(conv_id.data(), conv_id.size());
    h.chat_check = chat_check_of(conv_id);
    h.lora_hash  = lora_hash;
    h.n_tokens   = (uint64_t) c.n_tokens;
    uint64_t n_header = 0;
    {
        cd_writer cw;
        cd_put_header(cw, h);
        n_header = cw.n;
    }
    const uint64_t total  = n_header + 8 + 4 + 4 + 8 + 8 + c.data_tgt.size() + 8 + c.data_dft.size() + 8 + c.data_spec.size() + 8 + sizeof(CD_END);
    h.total = total;
    if (total > limit_bytes) {
        SRV_WRN("cache-disk: snapshot not written: %.1f MB, over the %.3f GB limit\n", total/1e6, limit_bytes/1e9);
        return false;
    }

    const std::string path = (fs::path(dir) / name).string();
    const std::string tmp  = path + cd_tmp_suffix();
    h.t_write = cd_now_us();
    FILE * f = cd_create(tmp);
    const int err_open = errno;
    cd_writer w { f, f != nullptr };
    int err_write = 0;
    if (f) {
        cd_put_header(w, h);
        w.hashing = true;
        w.put<int64_t>(c.n_tokens);
        w.put<int32_t>(c.pos_min);
        w.put<int32_t>(c.pos_max);
        w.put<uint64_t>(prefix);
        w.blob(c.data_tgt);
        w.blob(c.data_dft);
        w.blob(c.data_spec);
        w.hashing = false;
        w.put<uint64_t>(w.hash);
        w.bytes(CD_END, sizeof(CD_END));
        if (!w.ok && err_write == 0) {
            err_write = errno;
        }
        w.ok = w.ok && w.n == total;
        if (w.ok && fflush(f) != 0) {
            err_write = errno;
            w.ok = false;
        }
#ifndef _WIN32
        if (w.ok && fsync(fileno(f)) != 0) {
            err_write = errno;
            w.ok = false;
        }
#endif
        if (fclose(f) != 0 && w.ok) {
            err_write = errno;
            w.ok = false;
        }
    }
    std::error_code ec;
    if (!w.ok) {
        if (f) {
            fs::remove(tmp, ec);
        }
        SRV_ERR("cache-disk: the snapshot %s was not written (%s)\n", name.c_str(), strerror(!f ? err_open : err_write));
        return false;
    }
    // room under the limit, as a state file: the same order (not this chat's file, not this name)
    const std::string cname = chat_name(conv_id);
    std::vector<std::string> undeletable;
    while (total_bytes(name) + total > limit_bytes) {
        size_t oldest = SIZE_MAX;
        for (size_t i = 0; i < index.size(); i++) {
            const auto & e = index[i];
            if (e.name == name || e.name == cname || std::find(undeletable.begin(), undeletable.end(), e.name) != undeletable.end()) {
                continue;
            }
            if (oldest == SIZE_MAX || evicts_before(e, index[oldest])) {
                oldest = i;
            }
        }
        if (oldest == SIZE_MAX) {
            break;
        }
        const std::string oname = index[oldest].name;
        const bool     ochat = index[oldest].is_chat;
        const uint64_t ohash = index[oldest].chat_hash;
        if (!remove_entry(oldest, is_pinned(index[oldest]) ? "size limit, a pinned chat's entry written longest ago (no other is left)" :
                                                              "size limit, written longest ago")) {
            undeletable.push_back(oname);
        } else if (ochat) {
            remove_snaps_of(ohash, -1, "its chat left by the size limit");
        }
    }
    if (total_bytes(name) + total > limit_bytes) {
        fs::remove(tmp, ec);
        SRV_WRN("cache-disk: snapshot not written: %.1f MB do not fit under the %.3f GB limit\n", total/1e6, limit_bytes/1e9);
        return false;
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        const std::string msg = ec.message();
        fs::remove(tmp, ec);
        SRV_ERR("cache-disk: the rename of the snapshot %s failed (%s)\n", name.c_str(), msg.c_str());
        return false;
    }
    cd_fsync_dir(dir);
    // the rename replaced a file of the same name (another history of this chat at the same position)
    index.erase(std::remove_if(index.begin(), index.end(), [&](const entry & x) { return x.name == name; }), index.end());

    entry e;
    e.name          = name;
    e.is_snap       = true;
    e.chat_hash     = h.chat_hash;
    e.chat_check    = h.chat_check;
    e.lora_hash     = lora_hash;
    e.file_size     = total;
    e.t_write       = h.t_write;
    e.usable        = true;
    e.snap_n_tokens = c.n_tokens;
    e.snap_pos_min  = c.pos_min;
    e.snap_pos_max  = c.pos_max;
    e.snap_prefix   = prefix;
    index.push_back(std::move(e));

    // the per-chat cap: the chat's oldest snapshots (the smallest positions) beyond max_snaps go
    size_t n_dropped = 0;
    for (;;) {
        size_t n = 0, oldest = SIZE_MAX;
        for (size_t i = 0; i < index.size(); i++) {
            const auto & x = index[i];
            if (x.is_snap && x.chat_hash == h.chat_hash) {
                n++;
                if (oldest == SIZE_MAX || x.snap_n_tokens < index[oldest].snap_n_tokens) {
                    oldest = i;
                }
            }
        }
        if ((int32_t) n <= max_snaps || oldest == SIZE_MAX || !remove_entry(oldest, "the chat's oldest snapshot beyond --cache-disk-checkpoints")) {
            break;
        }
        n_dropped++;
    }
    if (fresh) {
        *fresh = true;
    }
    SRV_INF("cache-disk: snapshot written %s: the start of the message at %lld tokens (pos %d..%d), %.1f MB in %.1f ms; the chat has %zu on the disk%s\n",
            name.c_str(), (long long) c.n_tokens, c.pos_min, c.pos_max, total/1e6, (ggml_time_us() - t0)/1000.0,
            snapshot_positions(conv_id).size(), n_dropped > 0 ? " (the oldest dropped by the cap)" : "");
    return true;
}

size_t server_cache_disk::find_snapshot(const std::string & conv_id, uint64_t lora_hash, int64_t newer_than, int32_t pos_next,
                                        int32_t pos_min_thold, const server_tokens & tokens) const {
    finish();
    const uint64_t h  = fnv1a(conv_id.data(), conv_id.size());
    const uint64_t hc = chat_check_of(conv_id);
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < index.size(); i++) {
        const auto & e = index[i];
        if (!e.is_snap || !e.usable || e.chat_hash != h || e.chat_check != hc || e.lora_hash != lora_hash) {
            continue;
        }
        if (e.snap_n_tokens <= newer_than || e.snap_pos_max > pos_next || !(e.snap_pos_min < pos_min_thold || e.snap_pos_min == 0)) {
            continue;   // the server's own rule for a checkpoint it can go back to (server-context.cpp)
        }
        if (e.snap_n_tokens > (int64_t) tokens.size() || prefix_hash(tokens, e.snap_n_tokens) != e.snap_prefix) {
            continue;   // made for another history of this chat
        }
        if (best == SIZE_MAX || e.snap_n_tokens > index[best].snap_n_tokens) {
            best = i;
        }
    }
    return best;
}

bool server_cache_disk::snapshot_where(size_t i, int64_t & n_tokens, int32_t & pos_min, int32_t & pos_max) const {
    finish();
    if (i >= index.size() || !index[i].is_snap) {
        return false;
    }
    n_tokens = index[i].snap_n_tokens;
    pos_min  = index[i].snap_pos_min;
    pos_max  = index[i].snap_pos_max;
    return true;
}

bool server_cache_disk::read_snapshot(size_t i, const std::string & conv_id, common_prompt_checkpoint & out) {
    finish();
    const int64_t t0 = ggml_time_us();
    entry & e = index[i];
    const std::string path = (std::filesystem::path(dir) / e.name).string();
    bool ok = false;
    std::string why;
    FILE * f = nullptr;
    int64_t t_hash_us = 0;
    try {
        std::error_code ec;
        const uint64_t fsize = std::filesystem::file_size(path, ec);
        f = ec ? nullptr : fopen(path.c_str(), "rb");
        if (!f) {
            why = "cannot open";
        } else if (fsize > limit_bytes) {
            why = "larger than the size limit";
        } else {
            cd_reader r { f, fsize };
            cd_header h;
            const bool hdr = cd_get_header(r, h);
            if (!hdr || !cd_version_ok(h.version) || !(h.cfg == cfg) || !cfg.fits(h.n_tokens) || h.kind != 2u || h.total != fsize || h.lora_hash != e.lora_hash ||
                h.chat_hash != fnv1a(conv_id.data(), conv_id.size()) || h.chat_check != chat_check_of(conv_id)) {
                why = "the header no longer matches (changed on disk, truncated, another chat or other settings)";
            } else {
                r.hashing = true;
                common_prompt_checkpoint c;
                int32_t pmin = 0, pmax = 0;
                uint64_t ph = 0;
                r.get(c.n_tokens); r.get(pmin); r.get(pmax); r.get(ph);
                c.id_task = -1;
                c.pos_min = pmin; c.pos_max = pmax;
                r.blob(c.data_tgt); r.blob(c.data_dft); r.blob(c.data_spec);
                r.hashing = false;
                t_hash_us = r.t_hash_us;
                uint64_t sum = 0;
                r.get(sum);
                char end[8];
                r.bytes(end, sizeof(end));
                if (!r.ok || r.pos != fsize || memcmp(end, CD_END, sizeof(end)) != 0) {
                    why = "truncated or damaged contents";
                } else if (sum != r.hash) {
                    why = "checksum mismatch (the file was damaged or changed)";
                } else if (c.n_tokens != e.snap_n_tokens || ph != e.snap_prefix || c.data_tgt.empty()) {
                    why = "its contents do not match its index entry";
                } else {
                    out = std::move(c);
                    ok  = true;
                }
            }
        }
    } catch (const std::exception & ex) {
        ok  = false;
        why = std::string("cannot be read: ") + ex.what();
    }
    if (f) {
        fclose(f);
    }
    if (!ok) {
        e.usable = false;
        e.why    = why;
        SRV_WRN("cache-disk: refused snapshot %s: %s (left in place; the request re-reads)\n", e.name.c_str(), why.c_str());
        return false;
    }
    SRV_INF("cache-disk: snapshot read %s: %lld tokens (pos %d..%d), %.1f MB in %.1f ms (checksum %.1f ms)\n", e.name.c_str(),
            (long long) out.n_tokens, out.pos_min, out.pos_max, e.file_size/1e6, (ggml_time_us() - t0)/1000.0, t_hash_us/1000.0);
    return true;
}

size_t server_cache_disk::drop_snapshots_after(const std::string & conv_id, int64_t n_tokens, const server_tokens & tokens) {
    finish();
    // the chat's snapshots whose tokens before them are no longer the request's: another history, never usable again.
    // At any position, also at or before n_tokens (a snapshot there with another prefix is another history too)
    GGML_UNUSED(n_tokens);
    const uint64_t h = fnv1a(conv_id.data(), conv_id.size());
    size_t n = 0;
    for (size_t i = 0; i < index.size();) {
        const auto & e = index[i];
        if (e.is_snap && e.chat_hash == h &&
            (e.snap_n_tokens > (int64_t) tokens.size() || prefix_hash(tokens, e.snap_n_tokens) != e.snap_prefix) &&
            remove_entry(i, "made for a history the chat no longer has")) {
            n++;
            continue;
        }
        i++;
    }
    return n;
}

// A snapshot this reply wrote, when the chat file's save that should list it did not happen (no orphan)
bool server_cache_disk::remove_snapshot(const std::string & conv_id, int64_t n_tokens, const char * reason) {
    finish();
    const std::string name = snap_name(conv_id, n_tokens);
    for (size_t i = 0; i < index.size(); i++) {
        if (index[i].name == name) {
            return remove_entry(i, reason);
        }
    }
    return false;
}

// Whether the chat's snapshot at that position, made for this history, is on the disk
bool server_cache_disk::has_snapshot(const std::string & conv_id, int64_t n_tokens, const server_tokens & tokens) const {
    finish();
    const auto pos = snapshot_positions(conv_id, &tokens);
    return std::find(pos.begin(), pos.end(), n_tokens) != pos.end();
}

// A snapshot whose state llama.cpp did not accept (a size mismatch): never offered again (left in place)
void server_cache_disk::refuse_snapshot(size_t i, const char * why) {
    if (i >= index.size()) {
        return;
    }
    index[i].usable = false;
    index[i].why    = why;
    SRV_WRN("cache-disk: refused snapshot %s: %s (left in place; the request re-reads)\n", index[i].name.c_str(), why);
}
