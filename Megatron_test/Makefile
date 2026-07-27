ROOT := /home/xiajinyi25/Megatron_test

.PHONY: preflight setup verify dist-smoke clone

preflight:
	bash $(ROOT)/scripts/preflight.sh

setup:
	bash $(ROOT)/scripts/setup_conda_env.sh

verify:
	bash $(ROOT)/scripts/verify_conda_env.sh

dist-smoke:
	bash $(ROOT)/scripts/run_dist_smoke.sh

clone:
	bash $(ROOT)/scripts/clone_megatron_lm.sh
