"""Full-screen FIRMS-style map component for the existing Streamlit dashboard."""

from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st


def render_live_fire_map(observations: list[dict[str, Any]], *, height: int = 680) -> None:
    """Render an interactive Leaflet map using only supplied observation data.

    Satellite imagery is opt-in through ``FIRELINE_SATELLITE_TILE_URL``. The
    default OpenStreetMap layer is a transparent fallback, never represented as
    satellite imagery.
    """
    observation_json = json.dumps(observations, default=str).replace("</", "<\\/")
    satellite_url = json.dumps(os.getenv("FIRELINE_SATELLITE_TILE_URL", ""))
    satellite_attribution = json.dumps(os.getenv("FIRELINE_SATELLITE_ATTRIBUTION", "Authorized tile provider"))
    empty = "" if observations else '<div class="empty">LIVE FIRMS OBSERVATIONS CURRENTLY UNAVAILABLE<span>Empty live-data state — not a zero-fire claim</span></div>'
    html = f"""
<!doctype html><html><head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
html,body,#map{{width:100%;height:100%;margin:0;background:#07151e;font-family:Arial,sans-serif;overflow:hidden}}
.hud{{position:absolute;z-index:900;top:14px;left:16px;color:#effcff;text-shadow:0 1px 2px #000;font-size:13px;font-weight:700;line-height:1.5;pointer-events:none}}
.hud small{{color:#9ab6bf;font-size:10px;font-weight:400}}
.empty{{position:absolute;z-index:800;top:50%;left:50%;transform:translate(-50%,-50%);padding:14px 20px;background:#06151dcc;border:1px solid #6d8c96;border-radius:8px;color:#d5e9eb;text-align:center;font-size:11px;letter-spacing:.08em;pointer-events:none}}
.empty span{{display:block;margin-top:7px;color:#94b0b6;letter-spacing:0;font-size:10px}}
.tools{{position:absolute;z-index:900;bottom:12px;left:50%;transform:translateX(-50%);display:flex;gap:5px;padding:6px;background:#061522e8;border-radius:8px;box-shadow:0 5px 22px #0009}}
.tools button{{width:40px;height:36px;border:0;border-radius:4px;background:#10364b;color:#e5f7fa;font-size:18px;cursor:pointer}}
.tools button:hover{{background:#176883}} .tools .active{{background:#ed6a22}}
.leaflet-control-layers,.leaflet-control-zoom a{{background:#102e40!important;color:#e9fbff!important;border-color:#4c7180!important}}
.leaflet-control-attribution{{background:#061522bb!important;color:#b4c9cd!important}}
</style></head><body>
<div id="map"></div>{empty}
<div class="hud">THE FIRELINE | SATELLITE INTELLIGENCE<br><small id="status">NILGIRIS • FIRMS LIVE DATA</small></div>
<div class="tools">
<button title="Distance measurement" onclick="measure()">⌁</button>
<button title="Location marker" onclick="markerMode()">●</button>
<button title="Layer management" onclick="document.querySelector('.leaflet-control-layers-toggle').click()">▣</button>
<button title="Filters" class="active" onclick="filterInfo()">☷</button>
<button title="Export observations" onclick="exportJson()">⇩</button>
<button title="Share map view" onclick="shareView()">↗</button>
<button title="Help" onclick="help()">?</button>
<button title="Fullscreen" onclick="document.documentElement.requestFullscreen?.()">□</button>
<button title="Reset tool" onclick="resetTool()">×</button>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const observations={observation_json};
const bounds=[[11.30,76.60],[11.50,76.85]];
const map=L.map('map',{{zoomControl:false}}).fitBounds(bounds);
L.control.zoom({{position:'topleft'}}).addTo(map);
const osm=L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'© OpenStreetMap contributors'}}).addTo(map);
const satelliteUrl={satellite_url};
const satellite=satelliteUrl?L.tileLayer(satelliteUrl,{{maxZoom:19,attribution:{satellite_attribution}}}):null;
const fires=L.layerGroup().addTo(map); const simulated=L.layerGroup();
observations.forEach(o=>{{const frp=Number(o.frp_mw)||0; const radius=5+Math.min(14,Math.sqrt(Math.max(0,frp))); const confidence=Number(o.confidence); const opacity=Number.isFinite(confidence)?Math.max(.35,Math.min(1,confidence/100)):.8; L.circleMarker([o.latitude,o.longitude],{{radius,color:'#ff751c',fillColor:'#ffae46',fillOpacity:opacity,weight:2}}).bindPopup(`<b>NASA FIRMS hotspot</b><br>${{o.satellite||'unknown'}} / ${{o.instrument||'unknown'}}<br>FRP: ${{o.frp_mw??'missing'}} MW<br>Confidence: ${{o.confidence??'missing'}}<br>Acquired: ${{o.acquisition_date||''}} ${{o.acquisition_time||''}}<br><i>Unconfirmed satellite detection</i>`).addTo(fires)}});
const bases={{'OpenStreetMap':osm}}; if(satellite) bases['Authorized satellite imagery']=satellite;
L.control.layers(bases,{{'FIRMS hotspots (unconfirmed)':fires,'Simulated fire cells':simulated}},{{position:'topright'}}).addTo(map); L.control.scale({{position:'bottomleft'}}).addTo(map);
if(observations.length) document.getElementById('status').textContent=`FIRMS OBSERVATIONS • ${{observations.length}} • UNCONFIRMED`;
map.on('mousemove',e=>document.getElementById('status').textContent=`LAT ${{e.latlng.lat.toFixed(4)}} • LON ${{e.latlng.lng.toFixed(4)}}`);
let points=[]; let markerLayer=L.layerGroup().addTo(map);
function measure(){{points=[]; alert('Click two or more map points; the distance is shown after each click.'); map.once('click',function handler(e){{points.push(e.latlng); L.marker(e.latlng).addTo(markerLayer); if(points.length>1){{let a=points[points.length-2],b=points[points.length-1]; alert(`Segment distance: ${{map.distance(a,b).toFixed(1)}} m`)}} map.once('click',handler)}})}}
function markerMode(){{map.once('click',e=>{{L.marker(e.latlng).bindPopup(`Marker<br>Lat: ${{e.latlng.lat.toFixed(5)}}<br>Lon: ${{e.latlng.lng.toFixed(5)}}`).addTo(markerLayer).openPopup()}}); document.getElementById('status').textContent='CLICK MAP TO PLACE MARKER'}}
function filterInfo(){{alert('Use the FIRMS source and lookback filters in the Python dashboard sidebar.')}}
function exportJson(){{const blob=new Blob([JSON.stringify(observations,null,2)],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='firms_observations.json';a.click()}}
function shareView(){{const c=map.getCenter();const url=`#lat=${{c.lat.toFixed(5)}}&lon=${{c.lng.toFixed(5)}}&z=${{map.getZoom()}}`;navigator.clipboard?.writeText(location.origin+location.pathname+url);alert('Map view copied without credentials.')}}
function help(){{alert('Observed hotspots are unconfirmed NASA FIRMS detections. Simulated cells and risk layers remain separate.')}}
function resetTool(){{markerLayer.clearLayers();map.fitBounds(bounds);document.getElementById('status').textContent='NILGIRIS • FIRMS LIVE DATA'}}
</script></body></html>"""
    st.iframe(html, height=height)
