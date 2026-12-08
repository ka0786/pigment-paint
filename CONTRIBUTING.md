# Contributing to pigment-paint

Thanks for wanting to help. Pigment grows best through **new scenes, new creatures and media, and bug reports with a
scene file attached**.

## Set up

```bash
git clone https://github.com/ka0786/pigment-paint.git
cd pigment-paint
python3 -m venv .venv
.venv/bin/pip install -e ".[test,mcp]"
.venv/bin/python -m pytest -q -m "not slow" tests     # fast suite, under a minute
.venv/bin/python -m pytest -q tests                   # everything, including golden frames
```

You need `ffmpeg` on your PATH to render video.

## Ways to contribute

- **A scene for the gallery.** Add a JSON scene under `scenes/` (or a film folder), check it with
  `pigment-paint validate`, and put a still or short GIF in the pull request. Keep reference images small and say
  where they came from in `refs/README.md`: public domain, your own, or clearly licensed for reuse.
- **A creature, figure, brush or medium.** Look at how an existing one is built in `pigment/`, add it to the catalog,
  and add a test that paints it.
- **A bug.** Open an issue with the smallest scene that shows it, the command you ran and what you expected.
- **Docs.** [AGENTS.md](AGENTS.md) is the scene-format guide; corrections and examples are welcome.

## Rules of the house

- **Same picture unless you mean it.** Existing scenes and golden frames must stay pixel-identical unless your change
  is an intended visual fix. Say which in the pull request, and refresh goldens with
  `PIGMENT_GOLDEN_UPDATE=1 pytest tests`.
- **No speech synthesis.** Films carry their words on screen over a score. A cue may point at a `wav` you recorded.
- **Respectful depiction.** Stories with deities or sacred figures follow the traditional telling and show them with care.
- **Small pull requests.** One idea per pull request, with a test when it changes behaviour.

By contributing you agree that your work is released under the project's [MIT licence](LICENSE).
