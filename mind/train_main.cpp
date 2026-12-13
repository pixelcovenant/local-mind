// Trains the Paged Memory Model. Started by tools/train_supervisor.py, which
// passes every setting from content/pmm.json. SIGTERM or SIGINT stops it
// cleanly: it finishes the current step and saves a checkpoint.

#include <csignal>
#include <cstdio>
#include <exception>

#include <torch/torch.h>

#include "mind/device.h"
#include "mind/settings.h"
#include "mind/trainer.h"

namespace {

std::atomic<bool> stop_requested = false;

void request_stop(int) { stop_requested.store(true); }

}  // namespace

int main(int argument_count, char** arguments) {
  std::signal(SIGTERM, request_stop);
  std::signal(SIGINT, request_stop);
  try {
    const localmind::OptionMap options(argument_count, arguments);
    const torch::Device device = localmind::prepare_device(options.text("device"));
    localmind::Trainer trainer(localmind::read_model_settings(options), localmind::read_training_settings(options),
                               localmind::read_run_paths(options), device);
    trainer.run(stop_requested);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "pmm_train: %s\n", error.what());
    return 1;
  }
}
