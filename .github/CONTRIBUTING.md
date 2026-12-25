# Contributing to TokenWing

## Help with anything

Code, ideas, models, hardware tests, docs: improve or add whatever you'd like. Your own ideas are just as welcome. If they happen to fit where we're heading, that's a nice bonus.

**Where we're heading:**

- **More models.**
- **More hardware:** macOS on Apple Silicon, Intel GPUs, and whatever you've got.
- **Faster replies with drafting** (MTP and n-gram).
- **Sharper predictions and smarter memory use.**

## How a change gets in

Send a pull request, no issue needed. If you're working on something big, tell us on [Discord](https://runmyai.org/discord), so we're aware of it.

- One topic per pull request.
- New behaviour comes in as a setting, off by default.
- Fill in the pull request form: what changes, why, the impact on speed, memory and output, and how you tested it (your machine, and before and after numbers for speed). Write n/a where a box doesn't apply.
- Pull requests are squashed into one commit.
- You can use AI tools, as long as you understand every line you send.

Right now one person reviews everything, so a review can take a while and not everything can be accepted. Please don't take it personally.

## Your work, your name

You'll be credited for your work, and you keep the copyright to it.

On your first pull request, we ask you to sign a short [agreement](https://gist.github.com/HarinManiK/ba7a2d476a531a48d50238cfc3e34d15), once. It gives Harin, and whoever runs the project later, permanent rights to use, change, sell and relicense your contribution, so the project can keep going whatever comes next. What we've published under the [MIT license](../LICENSE) stays under it, and so does your work in it.

## Testing your change

[Testing](../docs/testing.md) has the details:

- `tokenwing-tools/testing/check.py` builds, runs the tests and tries a small model on your machine.
- `tokenwing-tools/testing/compare.py` measures before and after.

A change that shouldn't alter the output must still write the same text with the feature off. Small rounding differences between execution paths are fine.

[Architecture](../docs/architecture.md) maps the code, and [Design decisions](../docs/design-decisions.md) lists what has already been tried.

## Reporting a bug

Open an [issue](https://github.com/runmyai/tokenwing/issues/new/choose) and fill in the bug form. Not sure whether it's the app or the engine? Report it in [Run My AI](https://github.com/runmyai/run-my-ai/issues) and we'll move it.

For a question or an idea, use [Discussions](https://github.com/runmyai/tokenwing/discussions) or [Discord](https://runmyai.org/discord).
