#include "../include/IntegrationTimingLog.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>

namespace {

std::mutex g_integrationTimingMutex;
std::string g_integrationTimingLastDir;
bool g_integrationTimingHeaderWritten = false;

} // namespace

void logIntegrationTimingRow(
    const std::string& outputDir,
    unsigned int frame,
    const std::string& stage,
    double timeMs) {
    if (outputDir.empty()) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_integrationTimingMutex);

    if (outputDir != g_integrationTimingLastDir) {
        g_integrationTimingLastDir = outputDir;
        g_integrationTimingHeaderWritten = false;
    }

    const std::filesystem::path logPath =
        std::filesystem::path(outputDir) / "integration_timing_log.txt";
    std::ofstream logFile(logPath, std::ios::app);
    if (!logFile.is_open()) {
        return;
    }

    if (!g_integrationTimingHeaderWritten) {
        logFile << "Frame\tStage\tTime_ms\n";
        g_integrationTimingHeaderWritten = true;
    }

    logFile << std::fixed << std::setprecision(4);
    logFile << frame << "\t" << stage << "\t" << timeMs << "\n";
}
