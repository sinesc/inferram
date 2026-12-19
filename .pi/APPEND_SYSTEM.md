# Environment

- The parallel folder 'Strata' contains Strata, a Llama.cpp based inference engine. May be useful to look up algorithms and validate output. Bit-exact parity is not a goal.
- Playwright/Chromium is available but not in the path, check the 'Taking screenshots' global memory.
- The host system has 2 NVIDIA GPUs that are accessible from this dev-container. GPU0 will typically be occupied. GPU1 should be available.

# Testing/committing

- 5 minute maximum timeout on tests/validations etc. Be mindful of the user's time. Ask user when you absolutely need a longer timeout to move the project forward.
- Commit your work when done. Exception: Plans should be committed along with their implementation, not as a separate commit.

# Final response

- if there are any next steps/recommendations include them at the end of your summary