"""A touch-enabled, draggable four-corner Streamlit component."""
import base64
from io import BytesIO

import streamlit as st
from PIL import Image


_HTML = """
<div class="corner-editor">
  <canvas tabindex="0" aria-label="Document crop corners. Drag any numbered
  handle, or press 1 to 4 and use arrow keys."></canvas>
  <div class="hint">Drag corners 1–4 to the paper edges. Keyboard: select 1–4,
  then use arrow keys (Shift for larger steps).</div>
</div>
"""

_CSS = """
.corner-editor { width: 100%; font-family: inherit; }
canvas { display: block; width: 100%; height: auto; touch-action: none;
  border-radius: 8px; cursor: crosshair; outline-offset: 2px; }
.hint { font-size: .85rem; color: var(--st-text-color, #444); margin-top: .5rem; }
"""

_JS = r"""
export default function(component) {
  const {parentElement, data, setStateValue} = component;
  const canvas = parentElement.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const image = new Image();
  let points = data.points.map(p => [...p]);
  let active = -1, selected = 0;
  let before = null, pointer = null;
  let ready = false;
  const clamp = x => Math.min(1, Math.max(0, x));

  function render() {
    if (!ready) return;
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(image, 0, 0, w, h);
    const coords = points.map(([x,y]) => [x*(w-1), y*(h-1)]);
    const rect = canvas.getBoundingClientRect();
    const scale = w / Math.max(1, rect.width);
    ctx.beginPath();
    coords.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.closePath();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 4*scale;
    ctx.stroke();
    ctx.strokeStyle = '#52745a';
    ctx.lineWidth = 2.5*scale;
    ctx.stroke();
    coords.forEach(([x,y],i) => {
      ctx.beginPath();
      ctx.arc(x,y,11*scale,0,Math.PI*2);
      ctx.fillStyle = i === selected ? '#36543b' : '#52745a';
      ctx.fill();
      ctx.lineWidth=2*scale;
      ctx.strokeStyle='#ffffff';
      ctx.stroke();
      ctx.font='bold '+(11*scale)+'px sans-serif';
      ctx.fillStyle='#ffffff';
      ctx.textAlign='center';
      ctx.textBaseline='middle';
      ctx.fillText(String(i+1),x,y);
    });
  }

  function eventPoint(e) {
    const r = canvas.getBoundingClientRect();
    return [clamp((e.clientX-r.left)/r.width), clamp((e.clientY-r.top)/r.height)];
  }

  function save() {
    setStateValue('points', points.map(p => [...p]));
  }

  canvas.onpointerdown = e => {
    if (!ready || active !== -1 || (e.pointerType === 'mouse' && e.button !== 0)) return;
    const r = canvas.getBoundingClientRect(), p = eventPoint(e);
    const distances = points.map(([x,y]) => Math.hypot((x-p[0])*r.width,(y-p[1])*r.height));
    const nearest = distances.indexOf(Math.min(...distances));
    if (distances[nearest] > 32) return;
    e.preventDefault();
    canvas.focus({preventScroll:true});
    active = selected = nearest;
    pointer=e.pointerId;
    before=points.map(p=>[...p]);
    canvas.setPointerCapture(pointer);
    render();
  };
  canvas.onpointermove = e => {
    if (active < 0 || pointer !== e.pointerId) return;
    points[active] = eventPoint(e);
    render();
  };
  canvas.onpointerup = e => {
    if (active < 0 || pointer !== e.pointerId) return;
    // No click = no coordinate change. A drag commits on release.
    if (JSON.stringify(points) !== JSON.stringify(before)) {
      points[active] = eventPoint(e);
    }
    const changed = JSON.stringify(points) !== JSON.stringify(before);
    active=-1; pointer=null; before=null;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    render();
    if (changed) save();
  };
  canvas.onpointercancel = e => {
    if (pointer !== e.pointerId) return;
    if (before) points=before;
    active=-1; pointer=null; before=null;
    render();
  };
  canvas.onkeydown = e => {
    if (!ready || active >= 0) return;
    if (/^[1-4]$/.test(e.key)) {
      selected=Number(e.key)-1; e.preventDefault(); render(); return;
    }
    const dirs={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
    if (!dirs[e.key]) return;
    e.preventDefault();
    const step=e.shiftKey?10:1, [dx,dy]=dirs[e.key];
    points[selected]=[clamp(points[selected][0]+step*dx/Math.max(1,data.width-1)),
                      clamp(points[selected][1]+step*dy/Math.max(1,data.height-1))];
    render(); save();
  };

  const observer=new ResizeObserver(render);
  observer.observe(canvas);
  image.onload=()=>{
    canvas.width=image.naturalWidth; canvas.height=image.naturalHeight;
    ready=true; render();
  };
  image.src=data.image;
  return () => {
    observer.disconnect();
    image.onload=null;
    canvas.onpointerdown=canvas.onpointermove=canvas.onpointerup=
      canvas.onpointercancel=canvas.onkeydown=null;
  };
}
"""

_component = None


def edit_corners(image, corners, key, *, numeric=False):
    """Display four handles; return their coordinates in the original image."""
    global _component
    width, height = image.size
    if min(width, height) < 2:
        return corners
    initial = [[x / (width - 1), y / (height - 1)] for x, y in corners]

    # Older Streamlit installations can still use the numeric controls.
    if numeric or not hasattr(st.components, "v2"):
        st.caption("Adjust each corner's pixel coordinates.")
        output = []
        for i, (x, y) in enumerate(corners):
            left, right = st.columns(2)
            x = left.number_input(f"Corner {i+1} X", 0, width-1, int(x), key=f"{key}_x{i}")
            y = right.number_input(f"Corner {i+1} Y", 0, height-1, int(y), key=f"{key}_y{i}")
            output.append((int(x), int(y)))
        return tuple(output)

    if _component is None:
        _component = st.components.v2.component(
            "docurestore_corner_editor", html=_HTML, css=_CSS, js=_JS
        )
    # Pass the actual image as data, never interpolate user data into code.
    preview = image.convert("RGB")
    preview.thumbnail((900, 1100), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    preview.save(buffer, format="PNG", compress_level=3)
    encoded = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    state = st.session_state.get(key, {})
    points = state.get("points") or initial
    result = _component(
        data={"image": encoded, "points": points, "width": width, "height": height},
        default={"points": initial},
        key=key,
        on_points_change=lambda: None,
    )
    points = result.points if result.points is not None else points
    try:
        if len(points) != 4 or any(len(p) != 2 for p in points):
            return corners
        return tuple((round(max(0.0, min(1.0, float(x))) * (width-1)),
                      round(max(0.0, min(1.0, float(y))) * (height-1)))
                     for x, y in points)
    except (TypeError, ValueError, OverflowError):
        return corners
