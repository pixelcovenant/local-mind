#include "monitor/monitor_window.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QFontDatabase>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QScrollBar>
#include <QSplitter>
#include <QVBoxLayout>

#include "monitor/run_status.h"

namespace localmind {

namespace {

constexpr int kRefreshMilliseconds = 5000;
constexpr std::size_t kEventLines = 12;
constexpr int kWindowWidth = 1000;
constexpr int kWindowHeight = 820;
constexpr int kMegabytesPerGigabyte = 1024;
// Below this much free RAM the teacher will not start, and the desktop is at
// risk of being closed by the out-of-memory killer.
constexpr double kLowMemoryGigabytes = 4.0;
const char* kTeacherChatsFolder = "data/teacher_chats";
// The teacher server's own log sits beside the batch logs; it is not a batch.
const char* kTeacherServerLog = "localmind-teacher.log";

std::string read_text(const QString& path) {
  QFile file(path);
  if (!file.open(QIODevice::ReadOnly)) {
    return "";
  }
  return file.readAll().toStdString();
}

QLabel* add_status_row(QVBoxLayout* layout, const QString& title) {
  auto* row = new QHBoxLayout();
  auto* name = new QLabel("<b>" + title + "</b>");
  name->setMinimumWidth(110);
  auto* value = new QLabel(QObject::tr("reading..."));
  value->setTextInteractionFlags(Qt::TextSelectableByMouse);
  row->addWidget(name);
  row->addWidget(value, 1);
  layout->addLayout(row);
  return value;
}

QPlainTextEdit* make_text_box() {
  auto* box = new QPlainTextEdit();
  box->setReadOnly(true);
  box->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
  box->setLineWrapMode(QPlainTextEdit::WidgetWidth);
  return box;
}

}  // namespace

MonitorWindow::MonitorWindow(QString project_folder, QString run_folder)
    : project_folder_(std::move(project_folder)), run_folder_(std::move(run_folder)) {
  setWindowTitle(tr("Local Mind progress"));
  resize(kWindowWidth, kWindowHeight);
  auto* layout = new QVBoxLayout(this);

  auto* status_box = new QGroupBox(tr("Status"));
  auto* status_layout = new QVBoxLayout(status_box);
  training_service_label_ = add_status_row(status_layout, tr("Training"));
  training_label_ = add_status_row(status_layout, tr("Latest score"));
  teacher_service_label_ = add_status_row(status_layout, tr("Teacher"));
  teacher_label_ = add_status_row(status_layout, tr("Teacher batch"));
  graphics_label_ = add_status_row(status_layout, tr("Graphics card"));
  memory_label_ = add_status_row(status_layout, tr("Memory"));
  layout->addWidget(status_box);

  auto* splitter = new QSplitter(Qt::Vertical);
  auto* graph_box = new QGroupBox(tr("Scores"));
  auto* graph_layout = new QVBoxLayout(graph_box);
  graph_ = new ScoreGraph();
  graph_layout->addWidget(graph_);
  splitter->addWidget(graph_box);

  auto* sample_box = new QGroupBox(tr("What the model writes (new sample at every evaluation)"));
  auto* sample_layout = new QVBoxLayout(sample_box);
  sample_heading_ = new QLabel();
  sample_text_ = make_text_box();
  sample_layout->addWidget(sample_heading_);
  sample_layout->addWidget(sample_text_);
  splitter->addWidget(sample_box);

  auto* events_box = new QGroupBox(tr("Run events"));
  auto* events_layout = new QVBoxLayout(events_box);
  events_text_ = make_text_box();
  events_text_->setLineWrapMode(QPlainTextEdit::NoWrap);
  events_layout->addWidget(events_text_);
  splitter->addWidget(events_box);
  layout->addWidget(splitter, 1);

  connect(&timer_, &QTimer::timeout, this, &MonitorWindow::refresh);
  timer_.start(kRefreshMilliseconds);
  refresh();
}

void MonitorWindow::refresh() {
  refresh_training();
  refresh_teacher();
  refresh_memory();
  ask_service_state("localmind-training", training_service_label_, tr("training"));
  ask_service_state("localmind-teacher", teacher_service_label_, tr("teacher"));
  ask_graphics_state();
}

void MonitorWindow::refresh_training() {
  const std::vector<EvaluationRow> rows = current_history(parse_training_log(read_text(run_folder_ + "/log.csv")));
  if (rows.empty()) {
    training_label_->setText(tr("no evaluations yet in %1").arg(run_folder_));
  } else {
    const EvaluationRow& last = rows.back();
    training_label_->setText(tr("step %1, stage %2, English %3, conversation %4 bits/byte, %5 bytes/s, %6 h trained (%7)")
                                 .arg(static_cast<qlonglong>(last.step))
                                 .arg(QString::fromStdString(last.stage))
                                 .arg(last.english_bits, 0, 'f', 3)
                                 .arg(last.conversation_bits, 0, 'f', 3)
                                 .arg(last.bytes_per_second, 0, 'f', 0)
                                 .arg(last.training_hours, 0, 'f', 1)
                                 .arg(QString::fromStdString(last.time)));
  }
  graph_->set_rows(rows);

  const auto sample = parse_latest_sample(read_text(run_folder_ + "/samples.txt"));
  if (sample.has_value()) {
    const QString heading = QString::fromStdString(sample->heading);
    // Rewriting the same text would throw away the reader's scroll position.
    if (heading != shown_sample_heading_) {
      sample_heading_->setText(heading);
      sample_text_->setPlainText(QString::fromStdString(sample->text));
      shown_sample_heading_ = heading;
    }
  }

  QStringList events;
  for (const std::string& line : last_lines(read_text(run_folder_ + "/events.txt"), kEventLines)) {
    events << QString::fromStdString(line);
  }
  const QString events_joined = events.join('\n');
  if (events_joined != events_text_->toPlainText()) {
    events_text_->setPlainText(events_joined);
    events_text_->verticalScrollBar()->setValue(events_text_->verticalScrollBar()->maximum());
  }
}

void MonitorWindow::refresh_teacher() {
  const QString log_path = newest_teacher_log();
  if (log_path.isEmpty()) {
    teacher_label_->setText(tr("no batch has run yet"));
    return;
  }
  const TeacherBatchProgress progress = parse_teacher_batch_log(read_text(log_path));
  const QString state = progress.finished ? tr("finished") : tr("last update");
  teacher_label_->setText(tr("%1: %2 kept, %3 dropped; %4: %5")
                              .arg(QFileInfo(log_path).fileName())
                              .arg(progress.kept)
                              .arg(progress.dropped)
                              .arg(state)
                              .arg(QString::fromStdString(progress.last_line)));
}

void MonitorWindow::refresh_memory() {
  const auto memory = parse_memory_info(read_text("/proc/meminfo"));
  if (!memory.has_value()) {
    memory_label_->setText(tr("could not read /proc/meminfo"));
    return;
  }
  QString text = tr("%1 GB free of %2 GB, %3 GB of swap in use")
                     .arg(memory->available_gigabytes, 0, 'f', 1)
                     .arg(memory->total_gigabytes, 0, 'f', 1)
                     .arg(memory->swap_used_gigabytes, 0, 'f', 1);
  if (memory->available_gigabytes < kLowMemoryGigabytes) {
    text = "<span style='color:#d33'>" + text + tr(" (low)") + "</span>";
  }
  memory_label_->setText(text);
}

void MonitorWindow::ask_service_state(const QString& unit, QLabel* label, const QString& name) {
  auto* process = new QProcess(this);
  connect(process, &QProcess::finished, this, [process, label, name](int, QProcess::ExitStatus) {
    const QString state = QString::fromUtf8(process->readAllStandardOutput()).trimmed();
    if (state == "active") {
      label->setText("<span style='color:#2a2'>" + tr("%1 is running").arg(name) + "</span>");
    } else {
      label->setText(tr("%1 is not running (%2)").arg(name, state.isEmpty() ? tr("unknown") : state));
    }
    process->deleteLater();
  });
  connect(process, &QProcess::errorOccurred, this, [process, label](QProcess::ProcessError) {
    label->setText(tr("could not ask systemctl: %1").arg(process->errorString()));
    process->deleteLater();
  });
  process->start("systemctl", {"--user", "is-active", unit});
}

void MonitorWindow::ask_graphics_state() {
  auto* process = new QProcess(this);
  connect(process, &QProcess::finished, this, [this, process](int, QProcess::ExitStatus) {
    const auto graphics = parse_graphics_query(process->readAllStandardOutput().toStdString());
    if (graphics.has_value()) {
      graphics_label_->setText(tr("%1% busy, %2 of %3 GB memory used")
                                   .arg(graphics->utilization_percent, 0, 'f', 0)
                                   .arg(graphics->memory_used_gigabytes, 0, 'f', 1)
                                   .arg(graphics->memory_total_gigabytes, 0, 'f', 1));
    } else {
      graphics_label_->setText(tr("nvidia-smi gave no reading"));
    }
    process->deleteLater();
  });
  connect(process, &QProcess::errorOccurred, this, [this, process](QProcess::ProcessError) {
    graphics_label_->setText(tr("could not run nvidia-smi: %1").arg(process->errorString()));
    process->deleteLater();
  });
  process->start("nvidia-smi", {"--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"});
}

QString MonitorWindow::newest_teacher_log() const {
  QString newest;
  QDateTime newest_time;
  const QDir chats(project_folder_ + "/" + kTeacherChatsFolder);
  for (const QFileInfo& teacher : chats.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot)) {
    for (const QFileInfo& log : QDir(teacher.filePath()).entryInfoList({"*.log"}, QDir::Files)) {
      if (log.fileName() == kTeacherServerLog) {
        continue;
      }
      if (newest.isEmpty() || log.lastModified() > newest_time) {
        newest = log.filePath();
        newest_time = log.lastModified();
      }
    }
  }
  return newest;
}

}  // namespace localmind
