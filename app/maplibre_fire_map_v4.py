"""Stable MapLibre FIRMS-style map component for the default Fireline view."""

from __future__ import annotations

import html as html_lib
import json
import os
from typing import Any

import streamlit as st


def render_maplibre_fire_map(
    observations: list[dict[str, Any]],
    *,
    height: int = 790,
    diagnostic: str | None = None,
    center: tuple[float, float] = (76.72, 11.4),
    zoom: float = 9.0,
    bounds: dict[str, float] | None = None,
    state_label: str | None = None,
    theme: str = "dark",
    region_name: str = "Nilgiris",
    window_label: str = "7 days",
    active_sources: list[str] | None = None,
    last_refresh_utc: str | None = None,
) -> None:
    features = []
    for item in observations:
        try:
            lat, lon = float(item["latitude"]), float(item["longitude"])
        except (KeyError, TypeError, ValueError):
            continue
        features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": item})
    data = json.dumps({"type": "FeatureCollection", "features": features}, default=str).replace("</", "<\\/")
    tile_url = json.dumps(os.getenv("FIRELINE_SATELLITE_TILE_URL", ""))
    attribution = json.dumps(os.getenv("FIRELINE_SATELLITE_ATTRIBUTION", "Configured satellite provider"))
    b = bounds or {"west": 76.60, "south": 11.30, "east": 76.85, "north": 11.50}
    region_poly = json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[b["west"], b["south"]], [b["east"], b["south"]], [b["east"], b["north"]], [b["west"], b["north"]], [b["west"], b["south"]]]],
            },
            "properties": {"label": region_name},
        }],
    })
    state_text = state_label or ("LIVE_DATA_AVAILABLE" if features else "NO_ACTIVE_DETECTIONS")
    sources_str = ", ".join(active_sources) if active_sources else "MODIS_NRT, VIIRS_SNPP_NRT, VIIRS_NOAA20_NRT, VIIRS_NOAA21_NRT"
    refresh_str = last_refresh_utc or "Not yet refreshed"

    if features:
        empty = ""
    else:
        badge_cls = {
            "NO_ACTIVE_DETECTIONS": "state-ok",
            "PARTIAL_DATA": "state-warn",
            "STALE_DATA": "state-warn",
            "DATA_SOURCE_UNAVAILABLE": "state-err",
            "LOADING": "state-info",
        }.get(state_text, "state-ok")

        if state_text == "DATA_SOURCE_UNAVAILABLE":
            title = "NASA FIRMS DATA SOURCE UNAVAILABLE"
            desc = "All selected satellite feeds failed to respond. Check API credentials or network connectivity."
            api_status = "API connection failed"
        elif state_text == "STALE_DATA":
            title = "STALE CACHED SATELLITE DATA"
            desc = "Refresh failed; no recent detections in the selected filter window."
            api_status = "Refresh failed (stale cache active)"
        elif state_text == "PARTIAL_DATA":
            title = "NO ACTIVE DETECTIONS (PARTIAL SATELLITE DATA)"
            desc = "At least one satellite source succeeded with 0 detections while another source reported an error."
            api_status = "Partial API availability"
        else:
            title = "NO ACTIVE SATELLITE DETECTIONS"
            desc = "NASA FIRMS successfully returned an empty observation dataset for the selected region and time window. This does not establish that no wildfire exists."
            api_status = "HTTP 200 OK (Empty valid dataset)"

        diag_line = f"<div class='meta-row'><b>Note:</b> {html_lib.escape(diagnostic)}</div>" if diagnostic else ""
        empty = (
            f'<div class="empty" aria-label="LIVE FIRMS OBSERVATIONS CURRENTLY UNAVAILABLE">'
            f'<div class="state-badge {badge_cls}">{html_lib.escape(state_text)}</div>'
            f'<h3>{title}</h3>'
            f'<p>{desc}</p>'
            f'<div class="meta-grid">'
            f'<div><b>Region:</b> {html_lib.escape(region_name)}</div>'
            f'<div><b>Window:</b> {html_lib.escape(window_label)}</div>'
            f'<div><b>Detections:</b> 0</div>'
            f'<div><b>API Status:</b> {api_status}</div>'
            f'<div class="meta-full"><b>Active Sources:</b> {html_lib.escape(sources_str)}</div>'
            f'<div class="meta-full"><b>Last Successful Refresh:</b> {html_lib.escape(refresh_str)}</div>'
            f'<div class="meta-full"><i>Empty live-data state — not a zero-fire claim</i></div>'
            f'{diag_line}'
            f'</div></div>'
        )

    is_light = str(theme).strip().lower() == "light"
    if is_light:
        css_vars = (
            ":root{--bg-primary:#F4F7FB;--overlay-bg:rgba(255,255,255,0.95);--overlay-text:#172033;"
            "--muted-text:#334155;--border-col:#D9E1EC;--btn-bg:#FFFFFF;--btn-hover:#EAF0F7;--accent:#087EBA;"
            "--ctrl-filter:none;--shadow:0 4px 16px rgba(23,32,51,0.12)}"
        )
    else:
        css_vars = (
            ":root{--bg-primary:#080D14;--overlay-bg:rgba(10,16,32,0.88);--overlay-text:#F4F6FB;"
            "--muted-text:#A9B1C3;--border-col:rgba(255,255,255,0.16);--btn-bg:#1B1E26;--btn-hover:rgba(255,106,31,0.22);--accent:#3FE0FF;"
            "--ctrl-filter:invert(1);--shadow:0 12px 28px rgba(10,16,32,0.55)}"
        )

    html = """
<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="stylesheet" href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css"><style>
__CSS_VARS__
html,body,#map{width:100%;height:100%;margin:0;overflow:hidden;background:var(--bg-primary);font:12px Inter,Arial,sans-serif;color:var(--overlay-text)}
.hud{position:absolute;z-index:4;left:16px;top:16px;max-width:calc(100% - 120px);color:var(--overlay-text)}
.hud div{padding:9px 14px;background:var(--overlay-bg);border:1px solid var(--border-col);border-radius:18px;line-height:1.5;box-shadow:var(--shadow);backdrop-filter:blur(10px) saturate(160%);-webkit-backdrop-filter:blur(10px) saturate(160%)}
.hud small{color:var(--muted-text)}
.empty{position:absolute;z-index:4;left:50%;top:50%;transform:translate(-50%,-50%);width:min(480px,90vw);padding:18px 22px;color:var(--overlay-text);background:var(--overlay-bg);border:1px solid var(--border-col);border-radius:10px;box-shadow:var(--shadow)}
.empty h3{margin:8px 0 6px;font-size:14px;letter-spacing:.04em;color:var(--overlay-text)}
.empty p{margin:0 0 12px;font-size:12px;line-height:1.45;color:var(--muted-text)}
.state-badge{display:inline-block;padding:3px 9px;border-radius:999px;font-size:10px;font-weight:700;letter-spacing:.05em}
.state-ok{background:rgba(34,211,238,0.16);color:var(--accent);border:1px solid var(--accent)}
.state-warn{background:rgba(240,136,62,0.18);color:#f0883e;border:1px solid #f0883e}
.state-err{background:rgba(248,81,73,0.18);color:#f85149;border:1px solid #f85149}
.state-info{background:rgba(56,189,248,0.18);color:#38bdf8;border:1px solid #38bdf8}
.meta-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;font-size:11px;color:var(--muted-text);border-top:1px solid var(--border-col);padding-top:10px}
.meta-full,.meta-row{grid-column:1/-1}
.left{position:absolute;z-index:5;left:16px;top:118px;display:grid;gap:6px}
.left button,.bar button{border:1px solid var(--border-col);background:var(--btn-bg);color:var(--overlay-text);border-radius:12px;cursor:pointer;box-shadow:var(--shadow)}
.left button{width:36px;height:36px;font-size:21px}
.bar{position:absolute;z-index:5;bottom:12px;left:50%;transform:translateX(-50%);display:flex;gap:4px;padding:6px 8px;background:var(--overlay-bg);border:1px solid var(--border-col);border-radius:6px;box-shadow:var(--shadow)}
.bar button{width:42px;height:36px;border:0;font-size:18px;background:var(--btn-bg);color:var(--overlay-text)}
.bar button.active{background:#ef6d22;color:#fff}
.bar button:hover,.left button:hover{background:var(--btn-hover)}
.panel{display:none;position:absolute;z-index:6;right:12px;top:52px;width:250px;padding:12px;color:var(--overlay-text);background:var(--overlay-bg);border:1px solid var(--border-col);border-radius:6px;box-shadow:var(--shadow)}
.panel label{display:block;margin:8px 0 4px;color:var(--overlay-text)}
.panel select,.panel input{width:100%;box-sizing:border-box;background:var(--btn-bg);color:var(--overlay-text);border:1px solid var(--border-col);padding:5px;border-radius:4px}
.panel button{margin-top:10px;background:#ef6d22;color:#fff;border:0;padding:7px 10px;cursor:pointer;border-radius:4px}
.maplibregl-ctrl-group{background:var(--overlay-bg)!important;border:1px solid var(--border-col)!important}
.maplibregl-ctrl-group button{filter:var(--ctrl-filter)}
.maplibregl-ctrl-scale{background:var(--overlay-bg)!important;color:var(--overlay-text)!important;border-color:var(--border-col)!important}
.maplibregl-popup-content{background:var(--overlay-bg)!important;color:var(--overlay-text)!important;border:1px solid var(--border-col);box-shadow:var(--shadow)}
.maplibregl-popup-close-button{color:var(--overlay-text)!important}
</style></head><body><div id="map"></div>__EMPTY__<div class="hud"><div><b>THE FIRELINE | MULTI-SATELLITE INTELLIGENCE</b><br><small id="date">STATE: __STATE__</small><br><small id="coords">LAT: — | LON: —</small><br><small id="status">Basemap: OpenStreetMap • Detections unconfirmed</small></div></div><div class="left"><button title="Zoom in" id="zin">+</button><button title="Zoom out" id="zout">−</button><button title="Use device location" id="locate">⌖</button><button title="Locate Nilgiris" id="home">⌂</button></div><div id="filter-panel" class="panel"><b>FIRMS filters</b><label>Satellite source</label><select id="source"><option value="">All sources</option></select><label>Acquired after</label><input id="dateFilter" type="date"><label>Minimum confidence</label><input id="confidence" type="number" min="0" max="100" value="0"><label>Minimum FRP (MW)</label><input id="frp" type="number" min="0" value="0"><button id="apply">Apply filters</button></div><div class="bar"><button title="Distance measurement">⌁</button><button title="Location marker">●</button><button title="Rectangle selection">▭</button><button title="Polygon selection">⬠</button><button title="Toggle Heatmap / Layers">▣</button><button title="Filters">☷</button><button title="Screenshot">📷</button><button title="GeoJSON and CSV export">⇩</button><button title="Share">↗</button><button title="Help">?</button><button title="Fullscreen">□</button><button title="Close active tool">×</button></div><script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script><script>
const original=__DATA__,tileUrl=__TILE__,tileAttribution=__ATTR__,regionBounds=__REGION_POLY__,stateLabel=__STATE_JSON__,isLight=__IS_LIGHT__;
let currentGeoJson=original;
const osm={type:'raster',tiles:['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],tileSize:256,attribution:'© OpenStreetMap contributors'};
const mapSources={osm};
const osmPaint=isLight?{}:{'raster-brightness-max':0.34,'raster-brightness-min':0.0,'raster-saturation':-0.82,'raster-contrast':0.42};
const baseLayers=[{id:'osm',type:'raster',source:'osm',paint:osmPaint}];
if(tileUrl){mapSources.satellite={type:'raster',tiles:[tileUrl],tileSize:256,attribution:tileAttribution};baseLayers.unshift({id:'satellite',type:'raster',source:'satellite'});baseLayers[1].layout={visibility:'none'}}
const fireMap=new maplibregl.Map({container:'map',center:__CENTER__,zoom:__ZOOM__,preserveDrawingBuffer:true,style:{version:8,sources:mapSources,layers:baseLayers}});
const geolocate=new maplibregl.GeolocateControl({positionOptions:{enableHighAccuracy:true}});
fireMap.addControl(new maplibregl.NavigationControl({showCompass:true}),'top-right');
fireMap.addControl(geolocate,'top-right');
fireMap.addControl(new maplibregl.ScaleControl({unit:'metric'}),'bottom-left');
window.firelineMap=fireMap;
const setStatus=t=>document.getElementById('status').textContent=t;
const esc=t=>String(t??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let mapLoaded=false;
const emptySelection={type:'FeatureCollection',features:[]};
fireMap.on('error',e=>{if(tileUrl&&e&&e.sourceId==='satellite'){fireMap.setLayoutProperty('satellite','visibility','none');fireMap.setLayoutProperty('osm','visibility','visible');setStatus('Satellite tile unavailable; using OpenStreetMap basemap')}});
fireMap.on('load',()=>{
  mapLoaded=true;
  fireMap.addSource('region-boundary',{type:'geojson',data:regionBounds});
  fireMap.addLayer({id:'region-outline',type:'line',source:'region-boundary',paint:{'line-color':'#3FE0FF','line-width':2,'line-dasharray':[3,2]}});
  fireMap.addSource('firms',{type:'geojson',data:original,cluster:true,clusterRadius:45,clusterMaxZoom:12});
  fireMap.addSource('firms-heat',{type:'geojson',data:original});
  fireMap.addLayer({id:'firms-heatmap',type:'heatmap',source:'firms-heat',maxzoom:13,layout:{visibility:'none'},paint:{'heatmap-weight':['interpolate',['linear'],['coalesce',['get','frp_mw'],1],0,0.1,50,1],'heatmap-intensity':1.2,'heatmap-radius':20,'heatmap-opacity':0.75}});
  fireMap.addLayer({id:'clusters',type:'circle',source:'firms',filter:['has','point_count'],paint:{'circle-color':'#ff7b1c','circle-radius':['step',['get','point_count'],14,10,19,50,25]}});
  fireMap.addLayer({id:'counts',type:'symbol',source:'firms',filter:['has','point_count'],layout:{'text-field':['get','point_count_abbreviated'],'text-size':11},paint:{'text-color':'#fff'}});
  fireMap.addLayer({id:'points',type:'circle',source:'firms',filter:['!has','point_count'],paint:{'circle-radius':['interpolate',['linear'],['coalesce',['get','frp_mw'],2],0,5,30,10,100,15],'circle-color':['match',['get','source'],'MODIS_NRT','#38bdf8','VIIRS_SNPP_NRT','#f97316','VIIRS_NOAA20_NRT','#facc15','VIIRS_NOAA21_NRT','#fb7185','#ff9a24'],'circle-opacity':.88,'circle-stroke-color':'#ffffff','circle-stroke-width':1.2}});
  fireMap.addSource('selection',{type:'geojson',data:emptySelection});
  fireMap.addLayer({id:'selection-fill',type:'fill',source:'selection',paint:{'fill-color':'#35d98a','fill-opacity':0.18}});
  fireMap.addLayer({id:'selection-line',type:'line',source:'selection',paint:{'line-color':'#35d98a','line-width':2}});
  fireMap.on('click','points',event=>{const p=event.features[0].properties;new maplibregl.Popup().setLngLat(event.lngLat).setHTML('<b>NASA FIRMS: '+esc(p.source||p.satellite)+'</b><br>Satellite/Instr: '+esc(p.satellite)+' / '+esc(p.instrument)+'<br>FRP: '+esc(p.frp_mw)+' MW | Bright: '+esc(p.brightness_temperature_k)+' K<br>Confidence: '+esc(p.confidence)+' | Day/Night: '+esc(p.daynight||'n/a')+'<br>Acquired: '+esc(p.acquisition_date)+' '+esc(p.acquisition_time)+' UTC<br><i>Unconfirmed satellite detection; not a confirmed ground incident</i>').addTo(fireMap)});
  document.getElementById('date').textContent='STATE: '+stateLabel+' ('+original.features.length+' pts)';
  setStatus(original.features.length?'OpenStreetMap • FIRMS detections: '+original.features.length+' (unconfirmed)':'OpenStreetMap • '+stateLabel);
  const source=document.getElementById('source');
  [...new Set(original.features.map(f=>f.properties.source||f.properties.satellite).filter(Boolean))].sort().forEach(value=>{const option=document.createElement('option');option.value=value;option.textContent=value;source.appendChild(option)});
});
fireMap.on('mousemove',event=>document.getElementById('coords').textContent='LAT: '+event.lngLat.lat.toFixed(4)+' | LON: '+event.lngLat.lng.toFixed(4));
const buttons=document.querySelectorAll('.bar button');
let mode='',measurePoints=[],rectPoints=[],polyPoints=[],placedMarkers=[];
function setMode(next,idx){mode=next;buttons.forEach(b=>b.classList.remove('active'));if(idx!==undefined&&next)buttons[idx].classList.add('active')}
function pointInRing(pt,ring){let inside=false;for(let i=0,j=ring.length-1;i<ring.length;j=i++){const xi=ring[i][0],yi=ring[i][1],xj=ring[j][0],yj=ring[j][1];if(((yi>pt[1])!==(yj>pt[1]))&&(pt[0]<(xj-xi)*(pt[1]-yi)/((yj-yi)||1e-12)+xi))inside=!inside}return inside}
function applySpatialSelection(ring){
  if(mapLoaded){fireMap.getSource('selection').setData({type:'FeatureCollection',features:[{type:'Feature',geometry:{type:'Polygon',coordinates:[ring]},properties:{}}]})}
  const selected=original.features.filter(f=>pointInRing(f.geometry.coordinates,ring));
  currentGeoJson={...original,features:selected};
  if(mapLoaded)fireMap.getSource('firms').setData(currentGeoJson);
  setStatus('Selected area: '+selected.length+' FIRMS observation(s)');
}
function updateFilters(){
  const source=document.getElementById('source').value,date=document.getElementById('dateFilter').value,confidence=Number(document.getElementById('confidence').value||0),frp=Number(document.getElementById('frp').value||0);
  currentGeoJson={...original,features:original.features.filter(feature=>{const p=feature.properties;return(!source||(p.source||p.satellite)===source)&&(!date||(p.acquisition_date||'')>=date)&&Number(p.confidence||0)>=confidence&&Number(p.frp_mw||0)>=frp})};
  if(mapLoaded)fireMap.getSource('firms').setData(currentGeoJson);
  setStatus(currentGeoJson.features.length?'Filtered FIRMS observations: '+currentGeoJson.features.length+' (unconfirmed)':'No live FIRMS observations');
}
document.getElementById('apply').onclick=updateFilters;
document.getElementById('zin').onclick=()=>fireMap.zoomIn();
document.getElementById('zout').onclick=()=>fireMap.zoomOut();
document.getElementById('locate').onclick=()=>geolocate.trigger();
document.getElementById('home').onclick=()=>fireMap.flyTo({center:[76.72,11.4],zoom:9});
buttons[0].onclick=()=>{setMode('measure',0);measurePoints=[];setStatus('Click two points to measure distance')};
buttons[1].onclick=()=>{setMode('marker',1);setStatus('Click map to place a marker')};
buttons[2].onclick=()=>{setMode('rect',2);rectPoints=[];setStatus('Click two corners for rectangle selection')};
buttons[3].onclick=()=>{setMode('poly',3);polyPoints=[];setStatus('Click 3+ vertices then double-click to close polygon')};
buttons[4].onclick=()=>{if(!mapLoaded)return;const hVis=fireMap.getLayoutProperty('firms-heatmap','visibility');fireMap.setLayoutProperty('firms-heatmap','visibility',hVis==='none'?'visible':'none');if(tileUrl){const value=fireMap.getLayoutProperty('satellite','visibility');fireMap.setLayoutProperty('satellite','visibility',value==='none'?'visible':'none');fireMap.setLayoutProperty('osm','visibility',value==='none'?'none':'visible')}};
buttons[5].onclick=()=>{const panel=document.getElementById('filter-panel');panel.style.display=panel.style.display==='block'?'none':'block'};
buttons[6].onclick=()=>{try{const link=document.createElement('a');link.download='fireline-map.png';link.href=fireMap.getCanvas().toDataURL('image/png');link.click();setStatus('Map PNG downloaded')}catch(e){setStatus('Screenshot unavailable in this browser context')}};
buttons[7].onclick=()=>{const fc=currentGeoJson;const link=document.createElement('a');link.download='firms_observations.geojson';link.href=URL.createObjectURL(new Blob([JSON.stringify(fc,null,2)],{type:'application/geo+json'}));link.click();const rows=fc.features.map(feature=>feature.properties),columns=[...new Set(rows.flatMap(row=>Object.keys(row)))],csv=[columns.join(','),...rows.map(row=>columns.map(column=>JSON.stringify(row[column]??'')).join(','))].join(String.fromCharCode(10)),csvLink=document.createElement('a');csvLink.download='firms_observations.csv';csvLink.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));csvLink.click()};
buttons[8].onclick=()=>{const center=fireMap.getCenter();const base=(location.origin&&location.origin!=='null')?(location.origin+location.pathname):'';const share=base+'#lat='+center.lat.toFixed(5)+'&lon='+center.lng.toFixed(5)+'&z='+fireMap.getZoom().toFixed(2);navigator.clipboard?.writeText(share).catch(()=>{});setStatus('View coordinates copied: '+center.lat.toFixed(4)+', '+center.lng.toFixed(4))};
buttons[9].onclick=()=>alert('FIRMS markers are satellite detections, not confirmed ground fires. Filters and exports use supplied observations only.');
buttons[10].onclick=()=>document.documentElement.requestFullscreen?.();
buttons[11].onclick=()=>{setMode('');measurePoints=[];rectPoints=[];polyPoints=[];placedMarkers.forEach(m=>m.remove());placedMarkers=[];currentGeoJson=original;if(mapLoaded){fireMap.getSource('selection').setData(emptySelection);fireMap.getSource('firms').setData(original)}document.getElementById('filter-panel').style.display='none';fireMap.flyTo({center:[76.72,11.4],zoom:9,bearing:0,pitch:0});setStatus(original.features.length?'OpenStreetMap • FIRMS detections: '+original.features.length+' (unconfirmed)':'OpenStreetMap • '+stateLabel)};
fireMap.on('click',event=>{
  if(mode==='marker'){const m=new maplibregl.Marker({color:'#35d98a'}).setLngLat(event.lngLat).addTo(fireMap);placedMarkers.push(m);setMode('');setStatus('Marker placed')}
  else if(mode==='measure'){measurePoints.push(event.lngLat);if(measurePoints.length===2){const a=measurePoints[0],b=measurePoints[1],dx=(b.lng-a.lng)*111320*Math.cos(a.lat*Math.PI/180),dy=(b.lat-a.lat)*110540;setStatus('Measured distance: '+Math.hypot(dx,dy).toFixed(1)+' m');setMode('');measurePoints=[]}}
  else if(mode==='rect'){rectPoints.push(event.lngLat);if(rectPoints.length===2){const a=rectPoints[0],b=rectPoints[1];const ring=[[a.lng,a.lat],[b.lng,a.lat],[b.lng,b.lat],[a.lng,b.lat],[a.lng,a.lat]];applySpatialSelection(ring);setMode('');rectPoints=[]}}
  else if(mode==='poly'){polyPoints.push([event.lngLat.lng,event.lngLat.lat]);if(polyPoints.length>=3){const ring=[...polyPoints,polyPoints[0]];if(mapLoaded)fireMap.getSource('selection').setData({type:'FeatureCollection',features:[{type:'Feature',geometry:{type:'Polygon',coordinates:[ring]},properties:{}}]})}setStatus('Polygon vertices: '+polyPoints.length+' (double-click to finish)')}
});
fireMap.on('dblclick',event=>{if(mode==='poly'&&polyPoints.length>=3){event.preventDefault();const ring=[...polyPoints,polyPoints[0]];applySpatialSelection(ring);setMode('');polyPoints=[]}});
</script></body></html>"""
    html = (
        html.replace("__CSS_VARS__", css_vars)
        .replace("__EMPTY__", empty)
        .replace("__DATA__", data)
        .replace("__TILE__", tile_url)
        .replace("__ATTR__", attribution)
        .replace("__CENTER__", json.dumps([float(center[0]), float(center[1])]))
        .replace("__ZOOM__", json.dumps(float(zoom)))
        .replace("__REGION_POLY__", region_poly)
        .replace("__STATE__", state_text)
        .replace("__STATE_JSON__", json.dumps(state_text))
        .replace("__IS_LIGHT__", json.dumps(is_light))
    )
    st.iframe(html, height=height)
