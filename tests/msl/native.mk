# Invoke from the Slippi-AI root with MSL_ROOT set by scripts/msl_env.sh.
override BUILD_ROOT := $(CURDIR)/build/msl
MSL_EXTENSION := $(CURDIR)/slippi_ai/msl/native
include $(MSL_ROOT)/Makefile

cases := combat_smoke punish_smoke scenario_smoke
$(NATIVE_OBJ_DIR)/adapter-tests/%.o: $(CURDIR)/tests/msl/%.c $(NATIVE_FLAGS_STAMP)
	@mkdir -p "$(@D)"
	@"$(HOST_CC)" $(NATIVE_CPPFLAGS) $(NATIVE_CFLAGS) -MMD -MP -c "$<" -o "$@"
$(foreach case,$(cases),$(eval $(call link_native_smoke,$(NATIVE_BUILD)/$(case),$(NATIVE_OBJ_DIR)/adapter-tests/$(case).o)))
-include $(addprefix $(NATIVE_OBJ_DIR)/adapter-tests/,$(addsuffix .d,$(cases)))
.PHONY: check-adapter
check-adapter: $(addprefix $(NATIVE_BUILD)/,$(cases))
	@set -e; for binary in $^; do echo "$$binary"; "$$binary" "$(DATA)"; done
