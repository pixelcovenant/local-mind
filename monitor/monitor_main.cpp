#include <QApplication>
#include <QDir>
#include <QFileInfo>
#include <cstdio>

#include "monitor/monitor_window.h"

// Usage: localmind_monitor [run folder]   (default data/runs/pmm1)
// Run it from the project folder; tools/build.sh watch does that.
int main(int argument_count, char** arguments) {
  QApplication application(argument_count, arguments);
  const QString project_folder = QDir::currentPath();
  const QStringList given = QApplication::arguments();
  const QString run_folder = given.size() > 1 ? given[1] : project_folder + "/data/runs/pmm1";
  if (!QFileInfo(run_folder).isDir()) {
    std::fprintf(stderr, "No run folder at %s\n", run_folder.toLocal8Bit().constData());
    return 1;
  }
  localmind::MonitorWindow window(project_folder, run_folder);
  window.show();
  return QApplication::exec();
}
