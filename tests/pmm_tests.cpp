// Tests for the Paged Memory Model, run on the CPU with a tiny model.

#include <cmath>
#include <limits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>

#include <torch/torch.h>

#include "mind/byte_data.h"
#include "mind/chat_engine.h"
#include "mind/checkpoint.h"
#include "mind/device.h"
#include "mind/generation.h"
#include "mind/hand_set_start.h"
#include "mind/loss_scaler.h"
#include "mind/page_store.h"
#include "mind/ternary_kernel.h"
#include "mind/pmm_model.h"
#include "mind/settings.h"
#include "mind/sparse_adagrad.h"
#include "tests/check.h"

namespace {

namespace fs = std::filesystem;
using localmind::ModelSettings;
using localmind::PmmModel;

ModelSettings tiny_settings(bool ternary) {
  ModelSettings settings;
  settings.context_bytes = 16;
  settings.model_width = 32;
  settings.layer_count = 2;
  settings.attention_heads = 2;
  settings.memory_layers = {1};
  settings.memory_keys_per_half = 8;
  settings.memory_key_width = 8;
  settings.memory_heads = 2;
  settings.memory_top_k = 4;
  settings.workbench_width = 64;
  settings.ternary_weights = ternary;
  settings.loop_first_block = 1;
  settings.loop_last_block = 1;
  settings.loop_passes = 1;
  return settings;
}

torch::Tensor random_bytes(std::int64_t batch, std::int64_t time, std::uint64_t seed) {
  torch::manual_seed(seed);
  return torch::randint(0, localmind::kByteValues, {batch, time}, torch::kInt64);
}

fs::path fresh_temporary_folder(const std::string& name) {
  const fs::path folder = fs::temp_directory_path() / ("localmind_test_" + name);
  fs::remove_all(folder);
  fs::create_directories(folder);
  return folder;
}

// Wide enough for direct SSD reads (rows must be multiples of 512 bytes:
// 256 16-bit values), with every kind of layer and a small context memory.
ModelSettings chat_settings() {
  ModelSettings settings;
  settings.context_bytes = 16;
  settings.model_width = 256;
  settings.layer_count = 3;
  settings.attention_heads = 4;
  settings.memory_layers = {1};
  settings.memory_keys_per_half = 8;
  settings.memory_key_width = 16;
  settings.memory_heads = 2;
  settings.memory_top_k = 4;
  settings.workbench_width = 512;
  settings.ternary_weights = true;
  settings.context_memory_rows = 64;
  settings.loop_first_block = 1;
  settings.loop_last_block = 1;
  settings.loop_passes = 1;
  return settings;
}

// chat_settings with blocks 1 and 2 (the memory block and a workbench block)
// looped up to 3 times.
ModelSettings looped_chat_settings() {
  ModelSettings settings = chat_settings();
  settings.loop_first_block = 1;
  settings.loop_last_block = 2;
  settings.loop_passes = 3;
  return settings;
}

// Rounds the page tables to 16-bit, as the page files store them.
void round_pages_to_16_bit(PmmModel& model) {
  torch::NoGradGuard no_gradient;
  for (torch::Tensor table : model->memory_values()) {
    table.copy_(table.to(torch::kHalf).to(torch::kFloat32));
  }
}

// English-like text, repeated past the 1 MiB counting stretch.
fs::path write_sample_text(const fs::path& folder) {
  const std::string sentences =
      "The cat sat on the mat. The dog sat on the log. A bird sang in the tree, and the cat looked up. "
      "Then the dog ran to the gate, and the bird flew over the house. ";
  const fs::path path = folder / "english.bin";
  std::ofstream file(path, std::ios::binary);
  while (static_cast<std::int64_t>(file.tellp()) < 3 * (1 << 20)) {
    file << sentences;
  }
  return path;
}

double tensor_difference(const torch::Tensor& first, const torch::Tensor& second) {
  return (first - second).abs().max().item<double>();
}

}  // namespace

LM_TEST(later_bytes_never_change_earlier_predictions) {
  torch::manual_seed(1);
  PmmModel model(tiny_settings(false));
  torch::NoGradGuard no_gradient;
  torch::Tensor inputs = random_bytes(1, 16, 2);
  const torch::Tensor before = model->forward(inputs);
  inputs.index_put_({0, 10}, (inputs.index({0, 10}) + 1) % 256);
  const torch::Tensor after = model->forward(inputs);
  // Positions 0..9 must not see byte 10; position 10 onwards may change.
  LM_CHECK(tensor_difference(before.slice(1, 0, 10), after.slice(1, 0, 10)) == 0.0);
  LM_CHECK(tensor_difference(before.slice(1, 10, 16), after.slice(1, 10, 16)) > 0.0);
}

LM_TEST(memory_reads_stay_inside_the_page_memory) {
  torch::manual_seed(3);
  const ModelSettings settings = tiny_settings(false);
  PmmModel model(settings);
  torch::NoGradGuard no_gradient;
  const torch::Tensor state = torch::randn({2, 16, settings.model_width});
  const localmind::MemoryReads reads = model->memory_layers().at(0)->find_reads(state);
  LM_CHECK(reads.slots.min().item<std::int64_t>() >= 0);
  LM_CHECK(reads.slots.max().item<std::int64_t>() < settings.memory_slot_count());
  LM_CHECK(tensor_difference(reads.weights.sum(-1), torch::ones({2, 16, settings.memory_heads})) < 1e-5);
  // Each head reads top_k different slots.
  const torch::Tensor sorted = std::get<0>(reads.slots.sort(-1));
  LM_CHECK((sorted.slice(-1, 1, settings.memory_top_k) != sorted.slice(-1, 0, settings.memory_top_k - 1)).all().item<bool>());
}

LM_TEST(only_slots_that_were_read_get_a_gradient) {
  torch::manual_seed(4);
  const ModelSettings settings = tiny_settings(false);
  PmmModel model(settings);
  const torch::Tensor inputs = random_bytes(1, 4, 5);
  model->forward(inputs).sum().backward();
  const torch::Tensor gradient = model->memory_values().at(0).grad();
  LM_CHECK(gradient.defined());
  LM_CHECK(gradient.is_sparse());
  // 4 positions x 2 heads x 4 slots = at most 32 of the 64 slots.
  const std::int64_t touched = std::get<0>(torch::_unique(gradient.coalesce().indices()[0])).size(0);
  LM_CHECK(touched > 0);
  LM_CHECK(touched <= 32);
}

LM_TEST(sparse_adagrad_matches_hand_calculation) {
  torch::Tensor table = torch::zeros({4, 2}).requires_grad_(true);
  // Rows 1 and 3 read; row 1 read twice, so its gradients add up.
  const torch::Tensor indices = torch::tensor({1, 1, 3}, torch::kInt64).unsqueeze(0);
  const torch::Tensor gradient_values = torch::tensor({{1.0f, 1.0f}, {1.0f, 1.0f}, {3.0f, 4.0f}});
  table.mutable_grad() = torch::sparse_coo_tensor(indices, gradient_values, {4, 2});
  localmind::SparseRowAdagrad optimizer({table}, 0.5);
  optimizer.step();
  // Row 1: gradient (2, 2), mean square 4, scale 2 -> change -0.5 * (1, 1).
  // Row 3: gradient (3, 4), mean square 12.5, scale sqrt(12.5) -> -0.5 * (3, 4) / sqrt(12.5).
  const double row_three_scale = std::sqrt(12.5);
  const torch::Tensor expected = torch::tensor(
      {{0.0, 0.0}, {-0.5, -0.5}, {0.0, 0.0}, {-0.5 * 3.0 / row_three_scale, -0.5 * 4.0 / row_three_scale}}, torch::kFloat32);
  LM_CHECK(tensor_difference(table.detach(), expected) < 1e-5);
  LM_CHECK(!table.grad().defined());
}

LM_TEST(ternary_weights_use_three_values) {
  torch::manual_seed(6);
  localmind::TernaryLinear layer(16, 8, true);
  const torch::Tensor weight = layer->effective_weight().detach();
  const torch::Tensor distinct = std::get<0>(torch::_unique(weight));
  LM_CHECK(distinct.size(0) <= 3);
  // The non-zero values are +scale and -scale: one magnitude.
  const torch::Tensor magnitudes = distinct.abs();
  const torch::Tensor non_zero = magnitudes.masked_select(magnitudes > 0);
  LM_CHECK(non_zero.size(0) >= 1);
  LM_CHECK((non_zero.max() - non_zero.min()).item<double>() < 1e-6);
}

LM_TEST(same_seed_gives_same_model) {
  torch::manual_seed(7);
  PmmModel first(tiny_settings(true));
  torch::manual_seed(7);
  PmmModel second(tiny_settings(true));
  torch::NoGradGuard no_gradient;
  const torch::Tensor inputs = random_bytes(2, 16, 8);
  LM_CHECK(tensor_difference(first->forward(inputs), second->forward(inputs)) == 0.0);
}

LM_TEST(model_learns_a_repeated_pattern) {
  for (const bool ternary : {false, true}) {
    torch::manual_seed(9);
    PmmModel model(tiny_settings(ternary));
    torch::optim::AdamW dense(model->dense_parameters(), torch::optim::AdamWOptions(3e-3));
    localmind::SparseRowAdagrad memory(model->memory_values(), 0.05);
    const std::string pattern = "the cat sat on the mat. the cat sat on the mat. ";
    std::vector<std::int64_t> bytes(pattern.begin(), pattern.begin() + 17);
    const torch::Tensor window = torch::tensor(bytes, torch::kInt64).unsqueeze(0);
    const torch::Tensor inputs = window.slice(1, 0, 16);
    const torch::Tensor targets = window.slice(1, 1, 17);

    double first_loss = 0.0;
    double last_loss = 0.0;
    for (int step = 0; step < 300; ++step) {
      dense.zero_grad();
      memory.clear_gradients();
      const torch::Tensor loss = torch::nn::functional::cross_entropy(model->forward(inputs).reshape({-1, 256}), targets.reshape({-1}));
      if (step == 0) {
        first_loss = loss.item<double>();
      }
      last_loss = loss.item<double>();
      loss.backward();
      dense.step();
      memory.step();
    }
    LM_CHECK(last_loss < first_loss * 0.2);
  }
}

LM_TEST(checkpoint_round_trip_and_damaged_fallback) {
  const fs::path folder = fresh_temporary_folder("checkpoint");
  torch::manual_seed(10);
  PmmModel model(tiny_settings(true));
  torch::optim::AdamW dense(model->dense_parameters(), torch::optim::AdamWOptions(1e-3));
  localmind::SparseRowAdagrad memory(model->memory_values(), 0.05);
  localmind::TrainerState state;
  state.step = 42;
  state.stage = "conversation";
  localmind::save_checkpoint(folder.string(), model, dense, memory, state);

  torch::NoGradGuard no_gradient;
  const torch::Tensor inputs = random_bytes(1, 16, 11);
  const torch::Tensor first_logits = model->forward(inputs);

  // A second save with changed weights, then damage it.
  model->memory_values().at(0).add_(1.0);
  state.step = 43;
  localmind::save_checkpoint(folder.string(), model, dense, memory, state);
  std::ofstream(folder / "checkpoint" / "model.pt", std::ios::trunc) << "damaged";

  torch::manual_seed(99);
  PmmModel restored(tiny_settings(true));
  std::string loaded_from;
  const auto loaded = localmind::load_checkpoint(folder.string(), restored, nullptr, nullptr, loaded_from);
  LM_CHECK(loaded.has_value());
  LM_CHECK(loaded->step == 42);
  LM_CHECK(loaded->stage == "conversation");
  LM_CHECK(loaded_from.find("previous") != std::string::npos);
  LM_CHECK(tensor_difference(restored->forward(inputs), first_logits) == 0.0);
  fs::remove_all(folder);
}

LM_TEST(batches_are_windows_of_the_file) {
  const fs::path folder = fresh_temporary_folder("bytes");
  const fs::path path = folder / "data.bin";
  std::string content;
  for (int index = 0; index < 1000; ++index) {
    content.push_back(static_cast<char>(index % 251));
  }
  std::ofstream(path, std::ios::binary) << content;
  localmind::ByteFile file(path.string());
  std::mt19937_64 generator(12);
  const localmind::ByteBatch batch = localmind::sample_batch(file, nullptr, 0.0, 4, 32, generator);
  LM_CHECK(batch.inputs.size(0) == 4);
  LM_CHECK(batch.inputs.size(1) == 32);
  // Targets are the inputs moved one byte on: each byte's successor in the file.
  LM_CHECK(tensor_difference(batch.inputs.slice(1, 1, 32).to(torch::kFloat), batch.targets.slice(1, 0, 31).to(torch::kFloat)) == 0.0);
  const torch::Tensor expected_next = (batch.inputs + 1).remainder(251);
  LM_CHECK(tensor_difference(expected_next.to(torch::kFloat), batch.targets.to(torch::kFloat)) == 0.0);
  fs::remove_all(folder);
}

LM_TEST(settings_reject_impossible_models) {
  ModelSettings settings = tiny_settings(false);
  settings.memory_layers = {5};
  bool rejected = false;
  try {
    localmind::validate_model_settings(settings);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  LM_CHECK(rejected);

  bool missing_rejected = false;
  try {
    const localmind::OptionMap options(std::map<std::string, std::string>{{"context_bytes", "16"}});
    localmind::read_model_settings(options);
  } catch (const std::invalid_argument&) {
    missing_rejected = true;
  }
  LM_CHECK(missing_rejected);
}

LM_TEST(graphics_card_attention_matches_cpu_attention) {
  if (!torch::cuda::is_available()) {
    std::printf("  (skipped: no CUDA device)\n");
    return;
  }
  localmind::prepare_device("cuda");
  torch::manual_seed(13);
  const torch::Tensor query = torch::randn({2, 4, 64, 32});
  const torch::Tensor key = torch::randn({2, 4, 64, 32});
  const torch::Tensor value = torch::randn({2, 4, 64, 32});
  const torch::Tensor on_cpu = localmind::causal_attention(query, key, value);
  const torch::Device card(torch::kCUDA, 0);
  const torch::Tensor on_card = localmind::causal_attention(query.to(card), key.to(card), value.to(card)).to(torch::kCPU);
  LM_CHECK(tensor_difference(on_cpu, on_card) < 1e-4);
}

LM_TEST(model_trains_one_step_on_the_graphics_card) {
  if (!torch::cuda::is_available()) {
    std::printf("  (skipped: no CUDA device)\n");
    return;
  }
  const torch::Device card = localmind::prepare_device("cuda");
  torch::manual_seed(14);
  PmmModel model(tiny_settings(true));
  model->to(card);
  torch::optim::AdamW dense(model->dense_parameters(), torch::optim::AdamWOptions(1e-3));
  localmind::SparseRowAdagrad memory(model->memory_values(), 0.05);
  const torch::Tensor inputs = random_bytes(2, 16, 15).to(card);
  const torch::Tensor loss = model->forward(inputs).logsumexp(-1).mean();
  loss.backward();
  dense.step();
  memory.step();
  LM_CHECK(std::isfinite(loss.item<double>()));
}

LM_TEST(context_rows_match_for_one_byte_and_for_whole_windows) {
  torch::manual_seed(21);
  const ModelSettings settings = chat_settings();
  PmmModel model(settings);
  const torch::Tensor bytes = random_bytes(1, 16, 22);
  const auto rows = model->context_memory()->rows(bytes);
  std::uint8_t previous = 0;
  std::uint8_t before = 0;
  for (std::int64_t position = 0; position < 16; ++position) {
    const auto current = static_cast<std::uint8_t>(bytes[0][position].item<std::int64_t>());
    const auto expected = localmind::context_rows(current, previous, before, settings.context_memory_rows);
    for (std::size_t order = 0; order < 3; ++order) {
      LM_CHECK(rows[order][0][position].item<std::int64_t>() == expected[order]);
    }
    LM_CHECK(expected[2] >= 0 && expected[2] < settings.context_memory_rows);
    before = previous;
    previous = current;
  }
}

LM_TEST(page_store_reads_the_rows_that_were_written) {
  torch::manual_seed(23);
  const fs::path folder = fresh_temporary_folder("pages");
  const std::vector<torch::Tensor> tables = {torch::randn({40, 256}), torch::randn({10, 512})};
  localmind::export_page_tables(tables, folder.string(), 7);
  LM_CHECK(localmind::page_tables_match(folder.string(), 7));
  LM_CHECK(!localmind::page_tables_match(folder.string(), 8));

  localmind::PageStore pages(folder.string(), {{40, 256}, {10, 512}}, 0);
  localmind::PendingRead first = pages.start_read({{0, 39}, {0, 0}, {0, 17}});
  localmind::PendingRead second = pages.start_read({{1, 3}});
  // Collected in the opposite order to sending: each read gets its own rows.
  const torch::Tensor second_rows = pages.finish_read(second);
  const torch::Tensor first_rows = pages.finish_read(first);
  const torch::Tensor expected_first = tables[0].index_select(0, torch::tensor({39, 0, 17})).to(torch::kHalf).to(torch::kFloat32);
  LM_CHECK(tensor_difference(first_rows, expected_first) == 0.0);
  LM_CHECK(tensor_difference(second_rows[0], tables[1][3].to(torch::kHalf).to(torch::kFloat32)) == 0.0);
  LM_CHECK(pages.rows_read() == 4);
  LM_CHECK(pages.rows_from_ssd() == 4);

  bool refused = false;
  try {
    pages.start_read({{0, 40}});
  } catch (const std::out_of_range&) {
    refused = true;
  }
  LM_CHECK(refused);
  bool wrong_size_refused = false;
  try {
    localmind::PageStore wrong(folder.string(), {{41, 256}, {10, 512}}, 0);
  } catch (const std::runtime_error&) {
    wrong_size_refused = true;
  }
  LM_CHECK(wrong_size_refused);
}

// Runs the chat engine over 40 random bytes and returns the largest score
// difference from model->forward(passes) within the first context window.
double chat_engine_difference(PmmModel& model, std::int64_t passes, double loop_exit_change, const std::string& folder_name,
                              std::int64_t& rows_read, std::int64_t& passes_run) {
  const ModelSettings& settings = model->settings();
  const torch::Tensor bytes = random_bytes(1, 40, 25);
  torch::Tensor full;
  {
    torch::NoGradGuard no_gradient;
    full = model->forward(bytes.slice(1, 0, settings.context_bytes), passes)[0];
  }
  const fs::path folder = fresh_temporary_folder(folder_name);
  localmind::export_page_tables(model->memory_values(), folder.string(), 1);
  model->drop_page_memory_from_ram();
  LM_CHECK(model->memory_values()[0].numel() == 0);
  localmind::PageStore pages(folder.string(), model->page_table_shapes(), 0);
  // Two threads, so sharing work between threads is tested too.
  localmind::ChatEngine engine(model, pages, 2, loop_exit_change);

  double largest_difference = 0.0;
  for (std::int64_t position = 0; position < 40; ++position) {
    const auto byte = static_cast<std::uint8_t>(bytes[0][position].item<std::int64_t>());
    const std::vector<float> scores = engine.step(byte);
    const torch::Tensor engine_scores = torch::tensor(scores);
    LM_CHECK(torch::isfinite(engine_scores).all().item<bool>());
    // Past context_bytes the ring keeps the newest bytes; there is no full
    // pass to compare with, only that it keeps working.
    if (position < settings.context_bytes) {
      largest_difference = std::max(largest_difference, tensor_difference(engine_scores, full[position]));
    }
  }
  LM_CHECK(engine.position() == 40);
  rows_read = pages.rows_read();
  passes_run = engine.loop_passes_run();
  return largest_difference;
}

LM_TEST(chat_engine_with_ssd_pages_matches_the_full_forward_pass) {
  for (const bool ternary : {true, false}) {
    torch::manual_seed(24);
    ModelSettings settings = chat_settings();
    settings.ternary_weights = ternary;
    PmmModel model(settings);
    round_pages_to_16_bit(model);
    std::int64_t rows_read = 0;
    std::int64_t passes_run = 0;
    LM_CHECK(chat_engine_difference(model, 1, 0.0, "chat_pages", rows_read, passes_run) < 1e-3);
    // Each byte: one memory layer (2 heads x 4 slots) plus 3 context rows.
    LM_CHECK(rows_read == 40 * (2 * 4 + 3));
    LM_CHECK(passes_run == 40);
  }
}

// The trainer splits a batch into micro-batches and adds their gradients up;
// that is only the same training if no part of the model mixes the rows of a
// batch. Checks the dense and the sparse page-memory gradients both ways.
LM_TEST(micro_batches_give_the_same_gradients_as_one_batch) {
  const torch::Tensor inputs = random_bytes(4, 16, 34);
  const torch::Tensor targets = random_bytes(4, 16, 35);
  const auto gradients_for = [&](std::int64_t pieces) {
    torch::manual_seed(36);
    PmmModel model(looped_chat_settings());
    const std::vector<torch::Tensor> input_pieces = inputs.chunk(pieces);
    const std::vector<torch::Tensor> target_pieces = targets.chunk(pieces);
    for (std::int64_t piece = 0; piece < pieces; ++piece) {
      const torch::Tensor scores = model->forward(input_pieces[static_cast<std::size_t>(piece)], 2);
      const torch::Tensor loss = torch::nn::functional::cross_entropy(
          scores.reshape({-1, 256}), target_pieces[static_cast<std::size_t>(piece)].reshape({-1}));
      (loss / static_cast<double>(pieces)).backward();
    }
    std::vector<torch::Tensor> gradients;
    for (const torch::Tensor& parameter : model->parameters()) {
      gradients.push_back(parameter.grad().defined() ? parameter.grad().to_dense() : torch::zeros_like(parameter));
    }
    return gradients;
  };
  const std::vector<torch::Tensor> whole = gradients_for(1);
  const std::vector<torch::Tensor> halves = gradients_for(2);
  LM_CHECK(whole.size() == halves.size());
  for (std::size_t index = 0; index < whole.size(); ++index) {
    LM_CHECK(tensor_difference(whole[index], halves[index]) < 1e-5);
  }
}

LM_TEST(looped_core_runs_its_blocks_the_given_number_of_times) {
  torch::manual_seed(30);
  PmmModel model(looped_chat_settings());
  const torch::Tensor inputs = random_bytes(2, 16, 31);
  torch::NoGradGuard no_gradient;
  const torch::Tensor three_passes = model->forward(inputs, 3);
  LM_CHECK(tensor_difference(model->forward(inputs), three_passes) == 0.0);
  LM_CHECK(tensor_difference(model->forward(inputs, 1), three_passes) > 1e-4);
  for (const std::int64_t wrong_passes : {0, 4}) {
    bool refused = false;
    try {
      model->forward(inputs, wrong_passes);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    LM_CHECK(refused);
  }
}

LM_TEST(chat_engine_runs_every_loop_pass_and_matches_the_full_forward_pass) {
  torch::manual_seed(32);
  PmmModel model(looped_chat_settings());
  round_pages_to_16_bit(model);
  std::int64_t rows_read = 0;
  std::int64_t passes_run = 0;
  LM_CHECK(chat_engine_difference(model, 3, 0.0, "chat_loop_pages", rows_read, passes_run) < 1e-3);
  // The memory layer is inside the loop, so it reads its slots on every pass.
  LM_CHECK(rows_read == 40 * (3 * 2 * 4 + 3));
  LM_CHECK(passes_run == 40 * 3);
}

// With a threshold no pass can get under, every byte stops after one pass,
// and later bytes on the skipped passes' caches never get used: the engine
// must then equal the model run with one pass.
LM_TEST(chat_engine_stops_the_loop_early_when_a_pass_changes_little) {
  torch::manual_seed(33);
  PmmModel model(looped_chat_settings());
  round_pages_to_16_bit(model);
  std::int64_t rows_read = 0;
  std::int64_t passes_run = 0;
  const double always_stop = 1e30;
  LM_CHECK(chat_engine_difference(model, 1, always_stop, "chat_early_exit_pages", rows_read, passes_run) < 1e-3);
  LM_CHECK(passes_run == 40);
}

LM_TEST(chat_generation_feeds_every_written_byte_back_in) {
  torch::manual_seed(26);
  PmmModel model(chat_settings());
  const fs::path folder = fresh_temporary_folder("chat_generation");
  localmind::export_page_tables(model->memory_values(), folder.string(), 1);
  model->drop_page_memory_from_ram();
  localmind::PageStore pages(folder.string(), model->page_table_shapes(), 0);
  localmind::ChatEngine engine(model, pages, 1, 0.0);
  localmind::GenerationSettings settings;
  settings.max_bytes = 12;
  settings.temperature = 1.0;
  std::mt19937_64 generator(27);
  const std::string written = localmind::continue_chat(engine, "Hello", settings, generator);
  LM_CHECK(written.size() == 12);
  LM_CHECK(engine.position() == 5 + 12);
}

LM_TEST(loss_scaler_skips_overflowing_steps_and_grows_after_good_ones) {
  localmind::LossScaler scaler(1024.0, 2);
  torch::Tensor weight = torch::ones({3}, torch::requires_grad());
  weight.mutable_grad() = torch::full({3}, 2048.0);
  LM_CHECK(scaler.unscale_and_check({weight}));
  LM_CHECK(tensor_difference(weight.grad(), torch::full({3}, 2.0)) == 0.0);
  LM_CHECK(scaler.current_scale() == 1024.0);
  weight.mutable_grad() = torch::full({3}, 1024.0);
  LM_CHECK(scaler.unscale_and_check({weight}));
  LM_CHECK(scaler.current_scale() == 2048.0);

  weight.mutable_grad() = torch::tensor({1.0, std::numeric_limits<double>::infinity(), 1.0}, torch::kFloat32);
  LM_CHECK(!scaler.unscale_and_check({weight}));
  LM_CHECK(scaler.current_scale() == 1024.0);
  LM_CHECK(scaler.skipped_steps() == 1);

  // Sparse gradients (the page memory's) are unscaled too.
  torch::Tensor table = torch::zeros({4, 2}, torch::requires_grad());
  table.mutable_grad() = torch::sparse_coo_tensor(torch::tensor({{1}}, torch::kInt64), torch::full({1, 2}, 1024.0), {4, 2});
  LM_CHECK(scaler.unscale_and_check({table}));
  LM_CHECK(tensor_difference(table.grad().to_dense()[1], torch::ones({2})) == 0.0);
}

LM_TEST(hand_set_start_predicts_english_from_the_first_step) {
  torch::manual_seed(28);
  const fs::path folder = fresh_temporary_folder("hand_set");
  const localmind::ByteFile text(write_sample_text(folder).string());
  ModelSettings settings = chat_settings();
  settings.context_bytes = 64;
  settings.model_width = 256;
  settings.context_memory_rows = 4096;
  PmmModel random_model(settings);
  torch::manual_seed(28);
  PmmModel counted_model(settings);
  const localmind::HandSetStartReport report = localmind::apply_hand_set_start(counted_model, text, 2 * (1 << 20), 2.0);
  LM_CHECK(report.bytes_counted == 2 * (1 << 20));
  LM_CHECK(report.counted_bits_per_byte > 0.0 && report.counted_bits_per_byte < 1.5);

  std::mt19937_64 generator(29);
  const localmind::ByteBatch batch = localmind::sample_batch(text, nullptr, 0.0, 8, settings.context_bytes, generator);
  torch::NoGradGuard no_gradient;
  const auto bits = [&](PmmModel& model) {
    const torch::Tensor scores = model->forward(batch.inputs);
    return torch::nn::functional::cross_entropy(scores.reshape({-1, 256}), batch.targets.reshape({-1})).item<double>() /
           std::log(2.0);
  };
  const double random_bits = bits(random_model);
  const double counted_bits = bits(counted_model);
  std::printf("  random start %.2f bits/byte, hand-set start %.2f, counted pages alone %.2f\n", random_bits, counted_bits,
              report.counted_bits_per_byte);
  LM_CHECK(random_bits > 7.0);
  LM_CHECK(counted_bits < report.counted_bits_per_byte + 1.0);
  // The 1.58-bit patterns are exact: every head weight has one magnitude.
  const torch::Tensor head = counted_model->byte_head()->effective_weight();
  LM_CHECK(std::get<0>(torch::_unique(head.abs())).numel() == 1);
}

LM_TEST(a_normal_network_has_no_page_memory) {
  ModelSettings settings = tiny_settings(false);
  settings.memory_layers = {};
  PmmModel model(settings);
  LM_CHECK(model->memory_values().empty());
  LM_CHECK(model->dense_parameters().size() == model->parameters().size());
  LM_CHECK(model->page_table_shapes().empty());
}

LM_TEST(sixteen_bit_training_learns_on_the_graphics_card) {
  if (!torch::cuda::is_available()) {
    std::printf("  (skipped: no CUDA device)\n");
    return;
  }
  const torch::Device card = localmind::prepare_device("cuda");
  torch::manual_seed(30);
  PmmModel model(chat_settings());
  model->to(card);
  torch::optim::AdamW dense(model->dense_parameters(), torch::optim::AdamWOptions(3e-3));
  localmind::SparseRowAdagrad memory(model->memory_values(), 0.05);
  localmind::LossScaler scaler(65536.0, 50);
  const torch::Tensor pattern = torch::arange(0, 16, torch::kInt64).remainder(5).add(65).repeat({4, 1}).to(card);
  double first_bits = 0.0;
  double last_bits = 0.0;
  for (int step = 0; step < 150; ++step) {
    dense.zero_grad();
    memory.clear_gradients();
    torch::Tensor loss;
    {
      const localmind::HalfPrecisionScope half_precision(true);
      const torch::Tensor scores = model->forward(pattern.slice(1, 0, 15));
      loss = torch::nn::functional::cross_entropy(scores.reshape({-1, 256}), pattern.slice(1, 1, 16).reshape({-1}));
    }
    scaler.scale(loss).backward();
    if (scaler.unscale_and_check(model->parameters())) {
      dense.step();
      memory.step();
    }
    const double bits = loss.item<double>() / std::log(2.0);
    if (step == 0) {
      first_bits = bits;
    }
    last_bits = bits;
  }
  std::printf("  16-bit: %.2f -> %.3f bits/byte, %lld steps skipped\n", first_bits, last_bits,
              static_cast<long long>(scaler.skipped_steps()));
  LM_CHECK(first_bits > 6.0);
  LM_CHECK(last_bits < 0.5);
}

LM_TEST(packed_ternary_matrix_matches_the_full_precision_product) {
  torch::manual_seed(31);
  localmind::TernaryLinear linear(96, 40, true);
  const torch::Tensor weight = linear->effective_weight().detach();
  const localmind::PackedTernaryMatrix packed(weight);
  const torch::Tensor input = torch::randn({96});
  const torch::Tensor expected = torch::mv(weight, input);
  torch::Tensor output = torch::empty({40});
  packed.multiply(input.data_ptr<float>(), output.data_ptr<float>());
  LM_CHECK(tensor_difference(output, expected) < 1e-4);

  bool refused = false;
  try {
    localmind::PackedTernaryMatrix not_ternary(torch::randn({4, 8}));
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  LM_CHECK(refused);
}

LM_TEST(page_cache_keeps_recent_rows_and_replaces_old_ones) {
  torch::manual_seed(32);
  const fs::path folder = fresh_temporary_folder("page_cache");
  const std::vector<torch::Tensor> tables = {torch::randn({4096, 512})};
  localmind::export_page_tables(tables, folder.string(), 1);
  // 1 MB holds 1,024 rows of 1 KB.
  localmind::PageStore pages(folder.string(), {{4096, 512}}, 1);
  const auto read_rows = [&](std::int64_t first, std::int64_t count) {
    std::vector<localmind::PageAddress> addresses;
    for (std::int64_t row = first; row < first + count; ++row) {
      addresses.push_back({0, row});
    }
    localmind::PendingRead pending = pages.start_read(addresses);
    return pages.finish_read(pending);
  };
  read_rows(0, 100);
  LM_CHECK(pages.rows_from_ssd() == 100);
  const torch::Tensor again = read_rows(0, 100);
  LM_CHECK(pages.rows_from_ssd() == 100);  // all 100 came from the cache
  LM_CHECK(tensor_difference(again, tables[0].slice(0, 0, 100).to(torch::kHalf).to(torch::kFloat32)) == 0.0);
  // Reading 3,000 other rows pushes the first ones out of the 1,024-row cache.
  for (std::int64_t first = 1000; first < 4000; first += 100) {
    read_rows(first, 100);
  }
  const std::int64_t before = pages.rows_from_ssd();
  const torch::Tensor after_eviction = read_rows(0, 100);
  LM_CHECK(pages.rows_from_ssd() - before == 100);
  LM_CHECK(tensor_difference(after_eviction, tables[0].slice(0, 0, 100).to(torch::kHalf).to(torch::kFloat32)) == 0.0);
}
