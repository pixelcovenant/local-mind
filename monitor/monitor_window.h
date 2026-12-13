#pragma once

#include <QLabel>
#include <QPlainTextEdit>
#include <QProcess>
#include <QString>
#include <QTimer>
#include <QWidget>

#include "monitor/score_graph.h"

namespace localmind {

// The progress window: training, the teacher, graphics card and memory,
// the newest writing samples and the run's events. It only reads files and
// asks systemctl and nvidia-smi for status; it never changes anything.
class MonitorWindow : public QWidget {
 public:
  MonitorWindow(QString project_folder, QString run_folder);

 private:
  void refresh();
  void refresh_training();
  void refresh_teacher();
  void refresh_memory();
  void ask_service_state(const QString& unit, QLabel* label, const QString& name);
  void ask_graphics_state();
  QString newest_teacher_log() const;

  QString project_folder_;
  QString run_folder_;
  QTimer timer_;
  QLabel* training_label_;
  QLabel* training_service_label_;
  QLabel* teacher_service_label_;
  QLabel* teacher_label_;
  QLabel* graphics_label_;
  QLabel* memory_label_;
  ScoreGraph* graph_;
  QLabel* sample_heading_;
  QPlainTextEdit* sample_text_;
  QPlainTextEdit* events_text_;
  QString shown_sample_heading_;
};

}  // namespace localmind
