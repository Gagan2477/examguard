from __future__ import annotations


def render_dashboard_html() -> str:
    # Pure string template to avoid extra dependencies.
    return """<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Exam Proctoring Demo</title>
    <link rel="stylesheet" href="/static/styles.css" />
  </head>
  <body>
    <div class="topbar">
      <div class="title">Exam Proctoring — Live Demo</div>
      <div class="controls">
        <button id="btnStart">Start</button>
        <button id="btnStop">Stop</button>
        <button id="btnReport">Generate report</button>
      </div>
      <div class="meta" id="metaRun"></div>
    </div>

    <div class="grid">
      <div class="panel video">
        <div class="panelTitle">Live view</div>
        <img id="video" src="/api/video.mjpg" />
        <div class="hint">
          Seat polygons and per-student score are drawn on the video.
          Yellow/Red indicates rising suspicion.
        </div>
      </div>

      <div class="panel">
        <div class="panelTitle">Scores</div>
        <div id="scores" class="mono"></div>
      </div>

      <div class="panel">
        <div class="panelTitle">Recent events</div>
        <div id="events" class="mono"></div>
      </div>
    </div>

    <script src="/static/app.js"></script>
  </body>
</html>
"""

