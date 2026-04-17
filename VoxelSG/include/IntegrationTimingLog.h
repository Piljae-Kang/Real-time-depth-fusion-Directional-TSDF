#pragma once

#include <string>

/** Append one TSV row to outputDir/integration_timing_log.txt (thread-safe). */
void logIntegrationTimingRow(
    const std::string& outputDir,
    unsigned int frame,
    const std::string& stage,
    double timeMs);
