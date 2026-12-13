#pragma once

#include <QWidget>
#include <vector>

#include "monitor/run_status.h"

namespace localmind {

// Line graph of held-back English and conversation scores (bits per byte,
// lower is better) against training step.
class ScoreGraph : public QWidget {
 public:
  explicit ScoreGraph(QWidget* parent = nullptr);
  void set_rows(std::vector<EvaluationRow> rows);

 protected:
  void paintEvent(QPaintEvent* event) override;

 private:
  std::vector<EvaluationRow> rows_;
};

}  // namespace localmind
