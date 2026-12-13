#include "monitor/score_graph.h"

#include <QPainter>
#include <QPainterPath>
#include <algorithm>
#include <functional>

namespace localmind {

namespace {

constexpr int kMarginLeft = 56;
constexpr int kMarginRight = 16;
constexpr int kMarginTop = 28;
constexpr int kMarginBottom = 28;
constexpr int kGridLines = 4;
constexpr int kMinimumHeight = 220;
// Scores from the first minutes of a run are far above the rest and would
// squash the graph, so the vertical range is set by the later rows only.
constexpr double kShownFraction = 0.9;
constexpr double kRangePadding = 0.02;
const QColor kEnglishColor(66, 135, 245);
const QColor kConversationColor(240, 140, 40);
const QColor kGridColor(128, 128, 128, 70);

using ScoreOf = std::function<double(const EvaluationRow&)>;

}  // namespace

ScoreGraph::ScoreGraph(QWidget* parent) : QWidget(parent) { setMinimumHeight(kMinimumHeight); }

void ScoreGraph::set_rows(std::vector<EvaluationRow> rows) {
  rows_ = std::move(rows);
  update();
}

void ScoreGraph::paintEvent(QPaintEvent*) {
  QPainter painter(this);
  painter.setRenderHint(QPainter::Antialiasing);
  const QRectF plot(kMarginLeft, kMarginTop, width() - kMarginLeft - kMarginRight, height() - kMarginTop - kMarginBottom);
  if (rows_.size() < 2 || plot.width() <= 0 || plot.height() <= 0) {
    painter.drawText(rect(), Qt::AlignCenter, tr("Waiting for at least two evaluations"));
    return;
  }

  const std::size_t first_shown = static_cast<std::size_t>(static_cast<double>(rows_.size()) * (1.0 - kShownFraction));
  double lowest = rows_[first_shown].english_bits;
  double highest = lowest;
  for (std::size_t index = first_shown; index < rows_.size(); ++index) {
    lowest = std::min({lowest, rows_[index].english_bits, rows_[index].conversation_bits});
    highest = std::max({highest, rows_[index].english_bits, rows_[index].conversation_bits});
  }
  lowest -= kRangePadding;
  highest += kRangePadding;
  const double first_step = static_cast<double>(rows_[first_shown].step);
  const double last_step = static_cast<double>(rows_.back().step);
  const double step_range = std::max(1.0, last_step - first_step);

  painter.setPen(kGridColor);
  for (int line = 0; line <= kGridLines; ++line) {
    const double fraction = static_cast<double>(line) / kGridLines;
    const double y = plot.top() + fraction * plot.height();
    painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
    const double value = highest - fraction * (highest - lowest);
    painter.setPen(palette().color(QPalette::WindowText));
    painter.drawText(QRectF(0, y - 10, kMarginLeft - 6, 20), Qt::AlignRight | Qt::AlignVCenter, QString::number(value, 'f', 3));
    painter.setPen(kGridColor);
  }

  const auto draw_line = [&](const ScoreOf& score_of, const QColor& color) {
    QPainterPath path;
    for (std::size_t index = first_shown; index < rows_.size(); ++index) {
      const double x = plot.left() + (static_cast<double>(rows_[index].step) - first_step) / step_range * plot.width();
      const double clamped = std::clamp(score_of(rows_[index]), lowest, highest);
      const double y = plot.top() + (highest - clamped) / (highest - lowest) * plot.height();
      if (index == first_shown) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
    }
    painter.setPen(QPen(color, 2));
    painter.drawPath(path);
  };
  draw_line([](const EvaluationRow& row) { return row.english_bits; }, kEnglishColor);
  draw_line([](const EvaluationRow& row) { return row.conversation_bits; }, kConversationColor);

  painter.setPen(kEnglishColor);
  painter.drawText(QPointF(plot.left(), kMarginTop - 10), tr("English (held back)"));
  painter.setPen(kConversationColor);
  painter.drawText(QPointF(plot.left() + 170, kMarginTop - 10), tr("Conversation (held back)"));
  painter.setPen(palette().color(QPalette::WindowText));
  painter.drawText(QRectF(plot.left(), plot.bottom() + 4, plot.width(), 20), Qt::AlignLeft,
                   tr("step %1").arg(static_cast<qlonglong>(first_step)));
  painter.drawText(QRectF(plot.left(), plot.bottom() + 4, plot.width(), 20), Qt::AlignRight,
                   tr("step %1   (bits per byte, lower is better)").arg(static_cast<qlonglong>(last_step)));
}

}  // namespace localmind
