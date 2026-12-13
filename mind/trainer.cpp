#include "mind/trainer.h"

#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "mind/generation.h"
#include "mind/hand_set_start.h"

namespace localmind {

namespace {

namespace fs = std::filesystem;

constexpr double kSecondsPerHour = 3600.0;
constexpr double kSecondsPerMinute = 60.0;
// Evaluation windows come from a fixed seed, so every evaluation measures the
// same bytes and results can be compared over time.
constexpr std::uint64_t kEvaluationSeedOffset = 7919;
constexpr std::uint64_t kSampleSeedOffset = 104729;
constexpr std::uint64_t kPassSeedOffset = 15485863;
constexpr std::uint64_t kRollbackSeedOffset = 32452843;
constexpr const char* kLogFile = "log.csv";
constexpr const char* kSamplesFile = "samples.txt";
constexpr const char* kEventsFile = "events.txt";
constexpr const char* kEnglishSamplePrompt = "It was a quiet evening, and ";
constexpr const char* kChatSamplePrompt = "\x01Hello! What do you like to do on a rainy day?\x03\x02";

double bits_from_nats(double nats) { return nats / std::log(2.0); }

std::string current_time_text() {
  const std::time_t now = std::time(nullptr);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
  return buffer;
}

torch::Tensor byte_loss(PmmModel& model, const ByteBatch& batch, const torch::Device& device, std::int64_t passes) {
  const torch::Tensor logits = model->forward(batch.inputs.to(device), passes);
  return torch::nn::functional::cross_entropy(logits.reshape({-1, kByteValues}), batch.targets.to(device).reshape({-1}));
}

}  // namespace

Trainer::Trainer(ModelSettings model_settings, TrainingSettings training_settings, RunPaths paths, torch::Device device)
    : model_settings_(std::move(model_settings)),
      training_settings_(training_settings),
      paths_(std::move(paths)),
      device_(device),
      batch_generator_(training_settings.seed),
      pass_generator_(training_settings.seed + kPassSeedOffset) {
  if (training_settings_.half_precision && !device_.is_cuda()) {
    throw std::invalid_argument("half_precision training needs the cuda device");
  }
  fs::create_directories(paths_.run_folder);
  const fs::path data(paths_.data_folder);
  english_train_ = std::make_unique<ByteFile>((data / "english_train.bin").string());
  english_validation_ = std::make_unique<ByteFile>((data / "english_validation.bin").string());
  conversation_train_ = std::make_unique<ByteFile>((data / "conversation_train.bin").string());
  conversation_validation_ = std::make_unique<ByteFile>((data / "conversation_validation.bin").string());

  torch::manual_seed(training_settings_.seed);
  model_ = PmmModel(model_settings_);
  model_->to(device_);
  dense_optimizer_ = std::make_unique<torch::optim::AdamW>(
      model_->dense_parameters(),
      torch::optim::AdamWOptions(training_settings_.learning_rate).weight_decay(training_settings_.weight_decay));
  memory_optimizer_ = std::make_unique<SparseRowAdagrad>(model_->memory_values(), training_settings_.memory_learning_rate);
  if (training_settings_.half_precision) {
    loss_scaler_ = std::make_unique<LossScaler>(training_settings_.loss_scale_start, training_settings_.loss_scale_growth_steps);
  }

  std::string loaded_from;
  const auto loaded = load_checkpoint(paths_.run_folder, model_, dense_optimizer_.get(), memory_optimizer_.get(), loaded_from);
  if (loaded.has_value()) {
    state_ = loaded.value();
    // Continue the batch sequence instead of repeating it after a restart.
    batch_generator_.seed(training_settings_.seed + static_cast<std::uint64_t>(state_.step));
    pass_generator_.seed(training_settings_.seed + kPassSeedOffset + static_cast<std::uint64_t>(state_.step));
    log_message("resumed from " + loaded_from + " at step " + std::to_string(state_.step) + ", stage " + state_.stage);
  } else if (training_settings_.hand_set_start) {
    const auto counting_start = std::chrono::steady_clock::now();
    const HandSetStartReport report =
        apply_hand_set_start(model_, *english_train_, training_settings_.counting_bytes, training_settings_.counting_smoothing);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - counting_start).count();
    char summary[256];
    std::snprintf(summary, sizeof(summary),
                  "started a new model with the hand-set start: counted %.2f GB of English in %.0f s; "
                  "the counted pages alone score %.3f bits/byte on the counted text",
                  static_cast<double>(report.bytes_counted) / 1e9, seconds, report.counted_bits_per_byte);
    log_message(summary);
  } else {
    log_message("started a new model (random start)");
  }
}

void Trainer::run(const std::atomic<bool>& stop_requested) {
  using Clock = std::chrono::steady_clock;
  auto last_checkpoint = Clock::now();
  auto last_report = Clock::now();
  std::int64_t bytes_since_report = 0;
  double train_bits_sum = 0.0;
  std::int64_t train_steps_since_report = 0;

  while (!stop_requested.load()) {
    const auto step_start = Clock::now();
    const double train_bits = train_step();
    const double step_seconds = std::chrono::duration<double>(Clock::now() - step_start).count();
    state_.training_seconds_in_stage += step_seconds;
    state_.total_training_seconds += step_seconds;
    bytes_since_report += training_settings_.batch_size * model_settings_.context_bytes;
    train_bits_sum += train_bits;
    ++train_steps_since_report;

    if (state_.step % training_settings_.evaluate_every_steps != 0) {
      continue;
    }
    const double report_seconds = std::chrono::duration<double>(Clock::now() - last_report).count();
    const EvaluationResult result = evaluate();
    append_log_row(train_bits_sum / static_cast<double>(train_steps_since_report), result,
                   static_cast<double>(bytes_since_report) / report_seconds);
    last_report = Clock::now();
    bytes_since_report = 0;
    train_bits_sum = 0.0;
    train_steps_since_report = 0;
    if (is_spike(result)) {
      roll_back_to_checkpoint(result);
      continue;
    }
    update_curriculum(result);
    write_samples();

    // Checkpoints are saved only straight after a good evaluation, so a
    // blow-up between evaluations can never overwrite the last good one.
    const double minutes_since_checkpoint = std::chrono::duration<double>(Clock::now() - last_checkpoint).count() / kSecondsPerMinute;
    if (minutes_since_checkpoint >= training_settings_.checkpoint_every_minutes) {
      save_checkpoint(paths_.run_folder, model_, *dense_optimizer_, *memory_optimizer_, state_);
      log_message("checkpoint saved at step " + std::to_string(state_.step));
      last_checkpoint = Clock::now();
    }
  }
  if (is_spike(evaluate())) {
    log_message("stopped on request; held-back score had jumped, so the last good checkpoint was kept");
    return;
  }
  save_checkpoint(paths_.run_folder, model_, *dense_optimizer_, *memory_optimizer_, state_);
  log_message("stopped on request; checkpoint saved at step " + std::to_string(state_.step));
}

bool Trainer::is_spike(const EvaluationResult& result) const {
  return stage_metric(result) > state_.best_validation_bits + training_settings_.spike_tolerance_bits;
}

void Trainer::roll_back_to_checkpoint(const EvaluationResult& result) {
  const std::int64_t spike_step = state_.step;
  const double spike_bits = stage_metric(result);
  std::string loaded_from;
  const auto loaded = load_checkpoint(paths_.run_folder, model_, dense_optimizer_.get(), memory_optimizer_.get(), loaded_from);
  if (!loaded.has_value()) {
    throw std::runtime_error("held-back score jumped at step " + std::to_string(spike_step) + " and there is no checkpoint to roll back to");
  }
  state_ = loaded.value();
  ++rollbacks_;
  const std::uint64_t moved_seed =
      training_settings_.seed + static_cast<std::uint64_t>(state_.step) + static_cast<std::uint64_t>(rollbacks_) * kRollbackSeedOffset;
  batch_generator_.seed(moved_seed);
  pass_generator_.seed(moved_seed + kPassSeedOffset);
  if (loss_scaler_) {
    loss_scaler_ = std::make_unique<LossScaler>(training_settings_.loss_scale_start, training_settings_.loss_scale_growth_steps);
  }
  char message[256];
  std::snprintf(message, sizeof(message),
                "held-back score jumped to %.3f at step %lld (best %.3f); rolled back to %s at step %lld with different batches",
                spike_bits, static_cast<long long>(spike_step), state_.best_validation_bits, loaded_from.c_str(),
                static_cast<long long>(state_.step));
  log_message(message);
}

double Trainer::train_step() {
  model_->train();
  apply_learning_rate();
  const bool conversation_stage = state_.stage == kConversationStage;
  const ByteFile* second_file = conversation_stage ? conversation_train_.get() : nullptr;
  const double second_share = conversation_stage ? training_settings_.conversation_share : 0.0;
  const ByteBatch batch = sample_batch(*english_train_, second_file, second_share, training_settings_.batch_size,
                                       model_settings_.context_bytes, batch_generator_);

  dense_optimizer_->zero_grad();
  memory_optimizer_->clear_gradients();
  // One pass count for the whole batch, so splitting it changes nothing.
  const std::int64_t passes = draw_training_passes();
  const std::int64_t pieces = training_settings_.micro_batches;
  const std::vector<torch::Tensor> input_pieces = batch.inputs.chunk(pieces);
  const std::vector<torch::Tensor> target_pieces = batch.targets.chunk(pieces);
  double loss_value = 0.0;
  for (std::int64_t piece = 0; piece < pieces; ++piece) {
    const ByteBatch piece_batch{input_pieces[static_cast<std::size_t>(piece)], target_pieces[static_cast<std::size_t>(piece)]};
    torch::Tensor loss;
    {
      const HalfPrecisionScope half_precision(training_settings_.half_precision);
      loss = byte_loss(model_, piece_batch, device_, passes) / static_cast<double>(pieces);
    }
    if (loss_scaler_) {
      loss_scaler_->scale(loss).backward();
    } else {
      loss.backward();
    }
    loss_value += loss.item<double>();
  }
  if (!std::isfinite(loss_value)) {
    throw std::runtime_error("training loss is not finite at step " + std::to_string(state_.step));
  }
  bool gradients_usable = true;
  if (loss_scaler_) {
    gradients_usable = loss_scaler_->unscale_and_check(model_->parameters());
  }
  // A step whose 16-bit gradients overflowed changes nothing; the loss
  // scaler has already lowered the scale for the next one.
  if (gradients_usable) {
    torch::nn::utils::clip_grad_norm_(model_->dense_parameters(), training_settings_.gradient_clip);
    dense_optimizer_->step();
    memory_optimizer_->step();
  }

  ++state_.step;
  state_.bytes_seen += training_settings_.batch_size * model_settings_.context_bytes;
  return bits_from_nats(loss_value);
}

void Trainer::apply_learning_rate() {
  double rate = training_settings_.learning_rate;
  if (state_.step < training_settings_.warmup_steps) {
    rate *= static_cast<double>(state_.step + 1) / static_cast<double>(training_settings_.warmup_steps);
  }
  for (auto& group : dense_optimizer_->param_groups()) {
    static_cast<torch::optim::AdamWOptions&>(group.options()).lr(rate);
  }
}

// Every pass count from 1 to loop_passes is equally likely, so chat can stop
// the loop early for an easy byte and still get a state the later blocks
// were trained on (as in recurrent-depth models, docs/PRIOR_WORK.md).
std::int64_t Trainer::draw_training_passes() {
  if (model_settings_.loop_passes == 1) {
    return 1;
  }
  std::uniform_int_distribution<std::int64_t> passes(1, model_settings_.loop_passes);
  return passes(pass_generator_);
}

double Trainer::evaluate_file(const ByteFile& file, std::int64_t passes) {
  torch::NoGradGuard no_gradient;
  model_->eval();
  std::mt19937_64 evaluation_generator(training_settings_.seed + kEvaluationSeedOffset);
  double total_nats = 0.0;
  for (std::int64_t batch_index = 0; batch_index < training_settings_.evaluation_batches; ++batch_index) {
    const ByteBatch batch = sample_batch(file, nullptr, 0.0, training_settings_.batch_size,
                                         model_settings_.context_bytes, evaluation_generator);
    const HalfPrecisionScope half_precision(training_settings_.half_precision);
    total_nats += byte_loss(model_, batch, device_, passes).item<double>();
  }
  return bits_from_nats(total_nats / static_cast<double>(training_settings_.evaluation_batches));
}

EvaluationResult Trainer::evaluate() {
  EvaluationResult result;
  const std::int64_t most_passes = model_settings_.loop_passes;
  result.english_bits_per_byte = evaluate_file(*english_validation_, most_passes);
  result.conversation_bits_per_byte = evaluate_file(*conversation_validation_, most_passes);
  if (most_passes > 1) {
    result.english_one_pass_bits_per_byte = evaluate_file(*english_validation_, 1);
  }
  return result;
}

double Trainer::stage_metric(const EvaluationResult& result) const {
  if (state_.stage == kConversationStage) {
    return result.conversation_bits_per_byte;
  }
  return result.english_bits_per_byte;
}

void Trainer::update_curriculum(const EvaluationResult& result) {
  const double metric = stage_metric(result);
  if (metric < state_.best_validation_bits - training_settings_.plateau_min_improvement_bits) {
    state_.best_validation_bits = metric;
    state_.evaluations_without_improvement = 0;
  } else {
    ++state_.evaluations_without_improvement;
  }
  const bool plateaued = state_.evaluations_without_improvement >= training_settings_.plateau_patience_evaluations;

  if (state_.stage == kEnglishStage) {
    const double hours = state_.training_seconds_in_stage / kSecondsPerHour;
    const bool time_is_up = hours >= training_settings_.english_stage_max_hours;
    if (!plateaued && !time_is_up) {
      return;
    }
    log_message(std::string("English stage finished (") + (plateaued ? "held-back score stopped improving" : "time limit reached") +
                "); starting the conversation stage with English replay");
    state_.stage = kConversationStage;
    state_.training_seconds_in_stage = 0.0;
    state_.best_validation_bits = result.conversation_bits_per_byte;
    state_.evaluations_without_improvement = 0;
    return;
  }

  if (plateaued && !waiting_for_coding_data_logged_) {
    log_message("conversation stage stopped improving; the coding stage needs coding datasets approved by the owner. "
                "Training continues on conversation and English meanwhile.");
    waiting_for_coding_data_logged_ = true;
  }
}

void Trainer::write_samples() {
  std::mt19937_64 sample_generator(training_settings_.seed + kSampleSeedOffset + static_cast<std::uint64_t>(state_.step));
  GenerationSettings english_settings;
  english_settings.max_bytes = training_settings_.sample_bytes;
  english_settings.temperature = training_settings_.sample_temperature;
  const std::string english = generate_bytes(model_, kEnglishSamplePrompt, english_settings, sample_generator, device_);

  GenerationSettings chat_settings = english_settings;
  chat_settings.stop_byte = kTurnEnd;
  const std::string chat = generate_bytes(model_, kChatSamplePrompt, chat_settings, sample_generator, device_);

  std::ofstream file(fs::path(paths_.run_folder) / kSamplesFile, std::ios::app);
  file << "=== step " << state_.step << ", " << current_time_text() << ", stage " << state_.stage << "\n";
  file << "English: " << make_printable(std::string(kEnglishSamplePrompt) + english) << "\n";
  file << "Chat: " << make_printable(std::string(kChatSamplePrompt) + chat) << "\n\n";
}

void Trainer::append_log_row(double train_bits, const EvaluationResult& result, double bytes_per_second) {
  const fs::path path = fs::path(paths_.run_folder) / kLogFile;
  const bool new_file = !fs::exists(path);
  std::ofstream file(path, std::ios::app);
  if (new_file) {
    file << "time,step,bytes_seen,stage,train_bits_per_byte,english_validation_bits_per_byte,"
            "conversation_validation_bits_per_byte,bytes_per_second,training_hours\n";
  }
  file << current_time_text() << "," << state_.step << "," << state_.bytes_seen << "," << state_.stage << "," << train_bits
       << "," << result.english_bits_per_byte << "," << result.conversation_bits_per_byte << "," << bytes_per_second << ","
       << state_.total_training_seconds / kSecondsPerHour << "\n";
  std::printf("step %lld  stage %s  train %.3f  english %.3f  conversation %.3f bits/byte  %.0f bytes/s\n",
              static_cast<long long>(state_.step), state_.stage.c_str(), train_bits, result.english_bits_per_byte,
              result.conversation_bits_per_byte, bytes_per_second);
  if (model_settings_.loop_passes > 1) {
    std::printf("  looped core: english %.3f with 1 pass, %.3f with %lld passes\n", result.english_one_pass_bits_per_byte,
                result.english_bits_per_byte, static_cast<long long>(model_settings_.loop_passes));
  }
  if (loss_scaler_) {
    std::printf("  16-bit: loss scale %.0f, %lld steps skipped for overflow so far\n", loss_scaler_->current_scale(),
                static_cast<long long>(loss_scaler_->skipped_steps()));
  }
  std::fflush(stdout);
}

void Trainer::log_message(const std::string& message) {
  std::ofstream file(fs::path(paths_.run_folder) / kEventsFile, std::ios::app);
  file << current_time_text() << "  " << message << "\n";
  std::printf("%s  %s\n", current_time_text().c_str(), message.c_str());
  std::fflush(stdout);
}

}  // namespace localmind
