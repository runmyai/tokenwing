#pragma once

#include "server-common.h"

#include <cstdint>
#include <functional>

struct common_params;
struct llama_model;

// What the server tells us, on a background thread: on each day it is used one check without any ID (how often lately,
// version, system), and, each with its own switch, performance data, usage data and crash reports under a random ID. The
// first start ever says so before anything is sent. An engine started by an app tells nothing: the app does. The list of
// every field: runmyai.org/data. --no-stats or TOKENWING_NO_STATS turns the three off, TOKENWING_NO_UPDATE_CHECK the daily
// check, DO_NOT_TRACK=1 all of it; a build that cannot make HTTPS requests sends nothing.
//
// Call once, after the model has loaded. [figures]: the streaming engine's counters so far, null when it streams nothing.
void server_usage_stats_start(const common_params & params, const llama_model * model, int n_ctx, std::function<json()> figures);

// One request ended: its numbers are added to the record of the hour.
void server_usage_stats_request(int64_t n_prompt, double t_prompt_ms, int64_t n_gen, double t_gen_ms);

// The model could not be loaded: noted for the next start.
void server_usage_stats_load_failed(const common_params & params);

// Notes what came since the last record and ends a send that is still running, so the process can exit at once. Safe to
// call when nothing was started.
void server_usage_stats_stop();
