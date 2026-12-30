#ifndef SLIPPI_MSL_ADAPTER_H
#define SLIPPI_MSL_ADAPTER_H

#include "msl_extension.h"

MSL_API uint32_t msl_adapter_version(void);
MSL_API MslResult msl_batch_restore_start(MslBatch* batch, uint32_t env_index, const void* buffer,
                                          size_t buffer_size);

// After a fresh three-player team reset: victim 0, attackers 1 and 2.
MSL_API MslResult msl_batch_combo_practice_start(MslBatch* batch, const uint32_t random_seeds[],
                                                 const uint8_t reset_mask[], float teammate_range,
                                                 MslObservation observations[]);

// Configure once; reset samples and starts the scenario. Optional prepare
// exposes the next roster to host policy/name assignment before resetting.
MSL_API MslResult msl_batch_scenario_configure(MslBatch* batch, const MslScenarioConfig configs[],
                                               const uint8_t mask[]);
MSL_API MslResult msl_batch_scenario_prepare(MslBatch* batch, MslMatchConfig configs[],
                                             const uint8_t mask[]);
MSL_API MslResult msl_batch_scenario_status(const MslBatch* batch, MslScenarioStatus status[]);
MSL_API MslResult msl_batch_punish_windows(const MslBatch* batch, MslPunishWindow windows[]);

struct MslPuffSetup;
MSL_API MslResult msl_python_puff_opening(MslBatch* batch, const struct MslPuffSetup* starts,
                                          uint32_t count);

struct MslLedgeSetup;
MSL_API MslResult msl_python_ledge_setup(MslBatch* batch, const struct MslLedgeSetup* starts,
                                         uint32_t count);

/* Offline replay augmentation before the recorded history begins. */
MSL_API MslResult msl_python_replay_percent(MslBatch* batch, uint32_t lane,
                                            const uint8_t percent[4]);

MSL_API MslResult msl_python_rollout(MslBatch* batch, uint32_t count, const MslInput inputs[],
                                     const uint8_t mask[], MslObservation observations[],
                                     MslTerminal terminals[], MslRewardEvent events[],
                                     uint32_t passes[], const MslMatchConfig configs[],
                                     uint8_t fresh[]);

// Optional history for delayed actors that consume every intermediate POST.
MSL_API MslResult msl_python_window(MslBatch* batch, uint32_t count, const MslInput inputs[],
                                    const uint8_t mask[], MslObservation observations[],
                                    MslTerminal terminals[], MslRewardEvent events[],
                                    uint32_t passes[], int8_t holders[], MslScenarioStatus status[],
                                    uint8_t contacts[], const uint8_t lanes[],
                                    const MslMatchConfig configs[], uint8_t fresh[]);

#endif
