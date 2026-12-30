#ifndef MSL_REWARD_EVENTS_H
#define MSL_REWARD_EVENTS_H

#include "ft/forward.h"
#include "runtime/context.h"

void msl_reward_begin_frame(MslCoreMatch* match);
void msl_reward_finish_frame(MslCoreMatch* match);
void msl_reward_needle_contact(Fighter* owner, Fighter* victim, uint16_t volley);
/* Call after accepted damage is added to percentTemp, or immediately before
 * direct percent application, respectively. Neither hook changes gameplay. */
void msl_reward_fighter_damage(Fighter* attacker, Fighter* victim, float damage);
void msl_reward_queued_damage(Fighter* attacker, Fighter* victim, float damage);
void msl_reward_direct_damage(Fighter* attacker, Fighter* victim, float damage);

#endif
