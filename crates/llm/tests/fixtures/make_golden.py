"""
Generates python_golden.json: outputs of the Python GeoAgents for fixed
inputs, which the Rust tests must reproduce exactly.

Run it from the Python repository (it needs Django set up):

    GOLDEN_OUT=/path/to/python_golden.json OPENAI_API_KEY=dummy PYTHONHASHSEED=0 \
        .venv/bin/python manage.py shell -c "exec(open('<this file>').read())"

It also writes tools_catalog.json next to it: `export_tools_catalog()` of the
same process, because two tools build an `enum` from a set and its order
changes with the hash seed.
"""
import copy
import json
import os
from unittest.mock import patch

from django.test import override_settings

from agents_core.heuristics import (
    build_goal_signature, classify_goal_domain, goal_keywords, infer_analysis_types, infer_layers,
    normalize_goal, recommend_strategy, select_fallback_tools, select_initial_tools, tool_sequence_signature,
)
from agents_core.models import Agent, Run
from agents_gis.context import _current_agent, set_agent_context
from agents_llm import planner, synthesizer
from agents_llm.evals import score_plan, summarize
from agents_llm.plan_postprocessor import normalize_plan
from agents_llm.plan_validation import validate_plan, validate_plan_gis_references
from agents_llm.schemas import SYNTHESIS_SCHEMA, plan_schema
from agents_tools.introspection import export_tools_catalog
from examples.canonical_plans import CANONICAL_PLANNER_EXAMPLES

BBOX = {"west": -3.708, "south": 40.414, "east": -3.699, "north": 40.42}
CATALOG = [
    {"name": "portales", "table": "portales", "geom_col": "the_geom", "id_col": "id",
     "fields": ["numero", "calle", "tipo"], "filter_fields": ["numero", "calle", "tipo"],
     "geometry_kind": "point", "srid": 4326, "field_values": {"tipo": ["principal", "secundario"]}},
    {"name": "arquetas", "table": "arquetas", "geometry_kind": "point", "id_col": "gid",
     "fields": ["codigo", "estado"], "filter_fields": ["codigo"]},
    {"name": "tramos", "table": "tramos", "geometry_kind": "line",
     "fields": ["f%02d" % i for i in range(30)], "filter_fields": ["f%02d" % i for i in range(27)]},
    {"name": "parcelas", "table": "parcelas", "geometry_kind": "polygon", "fields": [], "filter_fields": []},
    {"name": "zonas", "table": "zonas", "geometry_kind": "polygon", "fields": ["nombre"], "filter_fields": ["nombre"]},
]
SPATIAL_TOOLS = [t["name"] for t in export_tools_catalog() if t["name"].startswith("spatial.")]

out = {"catalog": CATALOG, "bbox": BBOX}

# ── Planner prompts ────────────────────────────────────────────────────────
def planner_prompts(allowlist, profile, payload, execution_context=None):
    agent = Agent(
        name="Agente de prueba «ñ»", system_prompt='Eres un agente GIS.\nUsa "tramos" para la red.',
        profile=profile, tool_allowlist=allowlist, gis_layers_catalog=CATALOG, is_active=True,
    )
    run = Run(agent=agent, input_json=payload)
    token = set_agent_context(agent)
    try:
        with patch("agents_core.models.EpisodePattern.objects") as objects:
            objects.filter.side_effect = RuntimeError("no database")
            return {
                "allowlist": allowlist, "profile": profile, "payload": payload,
                "execution_context": execution_context,
                "agent_name": agent.name, "agent_system_prompt": agent.system_prompt,
                "system_prompt": planner.build_planner_system_prompt(run),
                "user_prompt": planner.build_planner_user_prompt(run, payload, execution_context=execution_context),
            }
    finally:
        _current_agent.reset(token)

out["planner_prompts"] = [
    planner_prompts(SPATIAL_TOOLS, "rich", {
        "goal": "¿Qué portales hay a menos de 60 m de la arqueta A-12? Traza la ruta de red",
        "map_context": {"bbox": BBOX, "zoom": 17.5},
    }),
    planner_prompts(["spatial.query_layer", "spatial.summary", "spatial.nearby"], "compact", {
        "goal": "Lista los tramos",
    }, execution_context={"attempt": 2, "failed": [{"id": "s1", "error": "boom", "ratio": 1e-05}]}),
]
out["tools_catalog_text"] = planner.render_tools_catalog(export_tools_catalog())
out["canonical_examples"] = CANONICAL_PLANNER_EXAMPLES
out["plan_schema"] = plan_schema(["spatial.nearby", "spatial.query_layer", "spatial.nearby"])
out["synthesis_schema"] = SYNTHESIS_SCHEMA
out["tool_verify_hints"] = planner.TOOL_VERIFY_HINTS
out["tool_planner_notes"] = planner.TOOL_PLANNER_NOTES

# ── Plan validation ────────────────────────────────────────────────────────
VALIDATE = [
    {"steps": [{"type": "tool", "name": "spatial.summary"}, {"type": "final"}]},
    {"steps": [
        {"id": "s2", "type": "tool", "name": "spatial.nearby", "depends_on": ["ghost"], "can_replan": 1,
         "args": {"point": {"lon": "$step:s1.data.items.0.lon", "lat": "$step:s1.data.items.0.lat"}}},
        {"id": "s1", "type": "tool", "name": "spatial.query_layer", "args": {}, "required": False,
         "timeout_s": 2.5, "max_retries": 2, "success_criteria": {"path": "data.items", "non_empty": True}},
        {"type": "final", "required": True, "hypothesis": "x"},
    ]},
    {"steps": [
        {"id": "a", "type": "tool", "name": "t1"},
        {"id": "a", "type": "tool", "name": "t2", "depends_on": ["a"]},
        {"id": "a", "type": "tool", "name": "t3", "args": {"x": "$step:a_b.data.n"}, "depends_on": ["a"]},
        {"id": "", "type": "tool", "name": "t4", "on_fail": "continue", "timeout_s": None, "retry_backoff_s": 0.0},
        {"type": "final"},
    ]},
    {"steps": []},
    {"steps": [{"type": "x"}]},
    {"steps": [{"type": "tool", "name": "t", "args": []}, {"type": "final"}]},
    {"steps": [{"type": "tool", "name": "t", "max_retries": 1.0}, {"type": "final"}]},
    {"steps": [{"type": "tool", "name": "t", "timeout_s": -2}, {"type": "final"}]},
    {"steps": [{"type": "tool", "name": "t", "success_criteria": {"gt": 1}}, {"type": "final"}]},
    {"steps": [{"type": "tool", "name": "t", "success_criteria": {"path": "a", "gt": 1, "lt": 3}}, {"type": "final"}]},
    {"steps": [{"type": "tool", "name": "t", "success_criteria": {"path": 5}}, {"type": "final"}]},
    {"steps": [{"type": "tool", "name": "t", "on_fail": "retry"}, {"type": "final"}]},
    {"steps": [{"type": "tool", "name": "t", "verification_target": 3}, {"type": "final"}]},
    {"steps": [{"id": "s1", "type": "tool", "name": "a", "depends_on": ["s2"]},
               {"id": "s2", "type": "tool", "name": "b", "depends_on": ["s1"]}, {"type": "final"}]},
    {"steps": [{"type": "tool", "name": "t"}]},
    {"steps": [{"type": "final"}, {"type": "tool", "name": "t"}]},
]
def run_validate(plan):
    try:
        return {"input": plan, "output": validate_plan(copy.deepcopy(plan))}
    except Exception as exc:
        return {"input": plan, "error": str(exc)}
out["validate_plan"] = [run_validate(p) for p in VALIDATE]

GIS_REFS = [
    {"steps": [{"type": "tool", "name": "spatial.query_layer", "args": {"layer": "tramos"}}]},
    {"steps": [{"type": "tool", "name": "spatial.nearby", "args": {"layer": "farolas"}}]},
    {"steps": [{"type": "final"}, {"type": "tool", "name": "spatial.intersects",
                                   "args": {"source_layer": "tramos", "target_layer": 7}}]},
    {"steps": [{"type": "tool", "name": "spatial.context_pack",
                "args": {"nearby": [{"layer": "zonas"}, {"layer": "x"}]}}]},
    {"steps": [{"type": "tool", "name": "spatial.context_pack",
                "args": {"intersections": [{"source_layer": "zonas", "target_layer": "y"}]}}]},
    {"steps": [{"type": "tool", "name": "spatial.aggregate", "args": {"layer": "nope"}}]},
]
def run_refs(plan):
    try:
        validate_plan_gis_references(copy.deepcopy(plan), CATALOG)
        return {"input": plan, "error": ""}
    except Exception as exc:
        return {"input": plan, "error": str(exc)}
out["gis_references"] = [run_refs(p) for p in GIS_REFS]

# ── Postprocessor ──────────────────────────────────────────────────────────
def tool(i, name, args, **extra):
    return {"id": "s%d" % i, "type": "tool", "name": name, "args": args, **extra}

MAP = {"bbox": BBOX, "zoom": 17}
POINT = {"lon": -3.7035, "lat": 40.417}
NORMALIZE = [
    ("¿Cuántos portales hay dentro de cada parcela?", "compact", MAP, None,
     [tool(1, "spatial.count_within", {"source_layer": "parcelas", "target_layer": "portales", "bbox": BBOX})]),
    ("Lista los tramos que hay en la vista actual.", "compact", MAP, None,
     [tool(1, "spatial.query_layer", {"layer": "tramos", "limit": 5000, "offset": "3", "include_geom": 1})]),
    ("busca por código", "rich", MAP, None,
     [tool(1, "spatial.query_layer", {"layer": "arquetas", "filters": {"codigo": "A-12"}, "limit": 1}),
      tool(2, "spatial.nearby", {"layer": "portales", "radius_m": "80000", "simplify_meters": "x",
                                 "point": {"lon": "$step:s1.data.items.0.lon", "lat": "$step:s1.data.items.0.lat"}},
           depends_on=["s1"])]),
    ("Resume qué hay en esta zona", "compact", MAP, None, []),
    ("Resume qué hay en esta zona", "investigate", MAP, None, []),
    ("¿Qué tramos intersectan con parcelas?", "compact", MAP, None, [tool(1, "spatial.nearby", {"layer": "tramos"})]),
    ("Traza la conexión entre los dos puntos", "rich", MAP, None,
     [tool(1, "spatial.network_trace", {"layer": "tramos", "start_point": {"lon": -3.707, "lat": 40.415},
                                        "end_point": {"lon": -3.70, "lat": 40.419}}, required=False)]),
    ("ruta", "rich", MAP, {"start_point": {"lon": -3.705, "lat": 40.416}}, [tool(1, "spatial.route_cost", {})]),
    ("zona", "rich", MAP, None,
     [tool(1, "spatial.network_service_area", {"layer": "tramos"}, success_criteria={"path": "data.area", "gt": 0})]),
    ("zona", "rich", MAP, None,
     [tool(1, "spatial.network_service_area", {"layer": "tramos", "origin_point": POINT, "metric": "length"},
           success_criteria={"path": "data.reachable_node_count", "gt": 3}, hypothesis="  ")]),
    ("Traza la conectividad de la red", "compact", MAP, None, []),
    ("Ruta de menor coste por la red", "rich", MAP, {"end_point": POINT}, []),
    ("Área de servicio de la red desde aquí", "compact", MAP, None, []),
    ("¿Qué portales hay cerca?", "compact", MAP, None, []),
    ("¿Qué portales hay cerca?", "compact", None, None, []),
    ("Explora la capa de zonas", "rich", {"zoom": 3}, None, []),
    ("Hola, ¿qué puedes hacer?", "rich", MAP, None, []),
    ("Lista las farolas de la vista", "rich", MAP, None,
     [tool(1, "spatial.query_layer", {"layer": "farolas"}), tool(2, "spatial.summary", {"per_layer_limit": "99",
                                                                                         "layers": [], "random_sample": 0})]),
    ("Lista los tramos", "rich", MAP, None, [tool(1, "spatial.query_layer", {})]),
    ("Tramos por tipo", "rich", MAP, None,
     [tool(1, "spatial.aggregate", {"layer": "tramos", "group_by": ["tipo"]}),
      tool(2, "spatial.aggregate", {"group_by": ["tipo"], "layer": "tramos"}),
      tool(3, "spatial.summary", {}), tool(4, "spatial.context_pack", {"simplify_meters": 80, "zoom": 3})]),
    ("puntos y zonas", "rich", MAP, None,
     [tool(1, "spatial.intersects", {"source_layer": "portales"}),
      tool(2, "spatial.intersects", {"source_layer": "portales", "target_layer": "nope"}),
      tool(3, "spatial.route_cost", {"layer": "nope"})]),
]
def run_normalize(goal, profile, map_context, trace_context, steps):
    plan = {"steps": [*steps, {"type": "final"}]}
    payload = {"goal": goal}
    if map_context is not None:
        payload["map_context"] = map_context
    if trace_context is not None:
        payload["trace_context"] = trace_context
    result = normalize_plan(copy.deepcopy(plan), payload, agent_profile=profile, gis_layers_catalog=CATALOG)
    return {"plan": plan, "payload": payload, "profile": profile, "output": result}
out["normalize_plan"] = [run_normalize(*case) for case in NORMALIZE]

# ── Synthesizer ────────────────────────────────────────────────────────────
def ok(name, data, **extra):
    return {"type": "tool", "ok": True, "name": name, "data": data, **extra}

ROWS = [{"id": i, "name": "n%d" % i, "count": i, "distance_m": i * 1.25, "geom": "POINT(0 0)",
         "notes": None, "ratio": 1 / 3 * i} for i in range(1, 8)]
STEPS = [
    {"type": "system", "ok": True, "name": "run.start", "data": {}},
    ok("spatial.summary", {"layers": [
        {"name": "tramos", "count": 12, "geom_types": [{"geom_type": "LINESTRING", "n": 12}, {"geom_type": None, "n": 1}]},
        {"name": "zonas", "count": 0, "geom_types": None},
    ]}),
    ok("spatial.context_pack", {
        "executive_summary": {"total_features_detected": 0, "total_layers_consulted": 3, "non_empty_layers": 2},
        "layers": [{"name": "tramos", "count": 12, "geometry_type": "LINESTRING", "sample_names": ["a", "b"]},
                   {"name": "zonas", "feature_count": 2.5, "dominant_geometry_type": "POLYGON"}],
        "highlights": ["h%d" % i for i in range(12)],
    }),
    ok("spatial.intersects", {"count_total": 3, "source_layer": "portales", "target_layer": "zonas", "items": [
        {"source_name": "A", "target_name": "Zona 1", "intersection_geom_type": "POINT"},
        {"source_id": 7, "target_label": "Zona 2"},
        {"source_id": 0, "target_id": 1},
    ]}, id="s3", hypothesis="Portales dentro de zonas", success_criteria={"path": "data.count_total", "gt": 0},
       verification={"status": "verified", "hypothesis": "", "observed": 3, "reason": "gt ok",
                     "criteria": {"path": "data.count_total", "gt": 0}}),
    ok("spatial.nearby", {"layer": "struct", "point": {"lon": -6.0, "lat": 37}, "radius_m": 100, "count_total": 2,
                          "items": [{"id": 1, "name": "Cabinet-1", "distance_m": 12.35, "geom_type": "POINT"},
                                    {"id": 2, "label": "Cabinet-2", "distance_m": 45},
                                    {"id": 3}, {"name": "", "label": ""}]},
       id="s4", verification={"status": "refuted", "target": "t", "observed": 0}),
    ok("spatial.nearby", {"layer": "x", "features": []}, id="s4b", verification={"status": "weird"}),
    ok("spatial.query_layer", {"count": 9, "layer": "tramos", "items": [
        {"id": 5, "name": "tramo_5", "geom_type": "LINESTRING", "lon": -6.055, "lat": 37.321, "length_m": 123.45,
         "area_m2": 0, "geom_geojson": "{" + "x" * 300 + "}", "desc": "d" * 250},
        {"id": 6, "geometry_type": "POLYGON", "lon": -6, "lat": 37, "area_m2": "1500.25", "length_m": None},
        {"id": None, "label": "L", "big": 1e16, "small": 1.5e-07, "half": 0.0000005, "nested": [1.23456789, {"wkt": "x", "v": 2.0000001}]},
    ]}, id="s5", verification={"status": "inconclusive", "reason": "no data"}),
    ok("spatial.network_trace", {"path_found": False, "reason": "no_valid_network_nodes", "node_count": 0, "segments": []}),
    ok("spatial.network_trace", {"ok_path": 1, "status_reason": "ok", "length_m": 250.5, "total_length_m": 0,
                                 "start_snap_m": 1.5, "end_snap_distance_m": 2,
                                 "features": [{"name": "seg-1"}, {"segment_name": "seg-2"}, {"label": ""}, {}]}),
    ok("spatial.aggregate", {"layer": "span", "group_by": ["category_n", "estado"],
                             "aggs": [{"func": "sum", "field": "length_m", "alias": "total"}, {"func": "avg", "field": "w"}],
                             "total_groups": 3, "groups": [
                                 {"category_n": "Fiber", "estado": None, "count": 120, "total": 1234.5678912, "avg_w": 2},
                                 {"category_n": "Duct", "count": 45},
                                 {"category_n": "O'Brien \"x\"", "estado": True, "count": 8}]}),
    ok("spatial.aggregate", {"layer": "span"}),
    ok("spatial.buffer", {"target_layer": "struct", "buffer_m": 50.0, "source": {"type": "point", "lon": -6.0, "lat": 37.0},
                          "count_total": 2, "items": [{"id": 1, "name": "Junction-A", "distance_m": 10.55},
                                                      {"id": 2, "name": "Cabinet-B", "distance_m": 38.25}, {"id": 3}]}),
    ok("spatial.buffer", {"target_layer": "struct", "buffer_m": 5, "source": {"type": "feature", "id": 9, "layer": "tramos"}}),
    ok("spatial.route_cost", {"layer": "span", "metric": "cost", "path_found": True, "total_cost": 2.345,
                              "total_length_m": 412, "segment_ids": list(range(1, 14)), "start_snap_m": 5.05, "end_snap_m": 8.0}),
    ok("spatial.route_cost", {"layer": "span", "path_found": False, "reason": "no_path"}),
    ok("spatial.dissolve", {"layer": "parcelas", "dissolve_field": "uso", "total_groups": 2, "dissolved_features": [
        {"uso": "residencial", "feature_count": 10, "dissolved_area_m2": 1234.56, "geom": "x"}, {"feature_count": 1}]}),
    ok("spatial.centroid", {"layer": "zonas", "count_total": 2, "items": [
        {"id": 1, "centroid_lon": -3.7, "centroid_lat": 40.41234567}, {"fid": 2, "centroid_lon": None}]}),
    ok("spatial.count_within", {"source_layer": "zonas", "target_layer": "portales", "count_total": 20,
                                "items": [{"id": 1, "count_within": 5}, {"fid": "b"}]}),
    ok("spatial.spatial_join", {"source_layer": "portales", "join_layer": "zonas", "join_type": "within", "items": ROWS}),
    ok("spatial.clip", {"source_layer": "tramos", "clip_layer": None, "items": [
        {"id": 1, "clipped_area_m2": 10.26}, {"id": 2, "clipped_length_m": "7.77"}, {"id": 3}, {"id": 4, "clipped_area_m2": 9}]}),
    ok("spatial.difference", {"source_layer": "parcelas", "subtract_layer": "zonas", "original_area_m2": 1000,
                              "difference_area_m2": 250.26, "subtracted_features": 3}),
    ok("spatial.difference", {"source_layer": "parcelas", "subtract_layer": "zonas"}),
    ok("spatial.grid_stats", {"layer": "portales", "cell_size_m": 100.0, "cells": [{"col": 1, "row": 2, "count": 9}, {"col": 0, "row": 0, "count": 1}]}),
    ok("spatial.cluster_dbscan", {"layer": "portales", "eps_m": 50, "min_points": 3, "cluster_count": 2, "noise_count": 4,
                                  "total_features": 30, "cluster_summary": [
                                      {"cluster_id": -1, "count": 4}, {"cluster_id": 0, "count": 20, "centroid_lon": -3.7012345, "centroid_lat": 40.4}]}),
    ok("spatial.convex_hull", {"layer": "portales", "feature_count": 30, "hull_area_m2": 1234567.891, "centroid_lon": -3.7, "centroid_lat": 40.41}),
    ok("spatial.convex_hull", {"layer": "portales"}),
    ok("spatial.voronoi", {"layer": "portales", "polygon_count": 3, "polygons": [
        {"id": 1, "voronoi_area_m2": 1000.5}, {"id": 2, "voronoi_area_m2": 2500}, {"id": 3, "voronoi_area_m2": 0}, {"id": 4, "voronoi_area_m2": 0.1}]}),
    ok("spatial.measure", {"layer": "tramos", "geometry_type": "line", "group_by": "tipo", "groups": [
        {"tipo": "A", "total_length_m": 12345.678}, {"tipo": None, "total_length_m": 0}, {"total_length_m": 999.5}, {"tipo": "D"}]}),
    ok("spatial.measure", {"layer": "parcelas", "geometry_type": "polygon", "group_by": "uso", "groups": [{"uso": "x", "total_area_m2": 2.5}]}),
    ok("spatial.measure", {"layer": "portales", "geometry_type": "point", "group_by": "tipo", "groups": [{"tipo": "x", "feature_count": 3}, {"tipo": "y"}]}),
    ok("spatial.measure", {"layer": "tramos", "geometry_type": "line", "totals": {"total_length_m": 1234567.5, "avg_length_m": 0.5}}),
    ok("spatial.measure", {"layer": "tramos", "geometry_type": "line", "totals": {}}),
    ok("spatial.measure", {"layer": "parcelas", "geometry_type": "polygon", "totals": {"total_area_m2": 1500}}),
    ok("spatial.measure", {"layer": "parcelas", "geometry_type": "polygon"}),
    ok("spatial.measure", {"layer": "portales", "geometry_type": "point", "totals": {"feature_count": 7}}),
    ok("spatial.overlay", {"layer_a": "parcelas", "layer_b": "zonas", "mode": "intersection", "result_area_m2": 98765.4321, "is_empty": False}),
    ok("spatial.overlay", {"layer_a": "parcelas", "layer_b": "zonas", "mode": "union", "is_empty": True}),
    ok("spatial.nearest_neighbor", {"source_layer": "portales", "neighbor_layer": "arquetas", "max_distance_m": 500, "pair_count": 3,
                                    "pairs": [{"distance_m": 0.1}, {"distance_m": 0.2}, {"distance_m": 1234.56}, {"distance_m": None}, {}]}),
    ok("spatial.nearest_neighbor", {"source_layer": "portales", "neighbor_layer": "arquetas", "pairs": []}),
    ok("spatial.within_distance", {"source_layer": "clients", "reference_layer": "nodes", "distance_m": 50, "total_within_distance": 60,
                                   "features": [{"fid": i, "name": "ONT-%03d" % i, "centroid_lon": -6.0, "centroid_lat": 37.0} for i in range(1, 31)]}),
    ok("spatial.topology_check", {"layer": "parcelas", "total_features_checked": 100, "invalid_geometry_count": 2,
                                  "is_topologically_clean": False, "overlapping_pairs_count": 3, "invalid_features": [{"id": 1, "reason": "Self-intersection"}]}),
    ok("spatial.topology_check", {"layer": "parcelas", "total_features_checked": 100, "is_topologically_clean": True}),
    ok("spatial.query_layer", {"layer": "big", "count_total": 20,
                               "items": [{"id": i, "notes": "n" * 190, "more": "ñ" * 190, "extra": "e" * 190} for i in range(20)]}),
    ok("utils.ping", {"pong": "x"}),
    {"type": "tool", "ok": False, "name": "spatial.aggregate", "error": "group_by field not allowed: secret",
     "id": "s9", "verification_target": "vt", "success_criteria": {"path": "data.groups", "non_empty": True}},
    {"type": "tool", "name": "spatial.summary"},
    {"type": "final"},
]
PLAN = {"steps": [{"type": "tool", "name": "spatial.summary"}, {"type": "tool", "tool": "spatial.nearby", "name": "x"},
                  {"type": "tool"}, {"type": "final"}]}
SESSION = [{"run_id": 1, "goal": "antes", "ok": True, "final_text": "Había 3."},
           {"run_id": 2, "goal": "fallo", "ok": False, "error": "x"}, {"run_id": 3, "goal": "vacío", "ok": True, "final_text": ""}]

syn = {"step_outputs": STEPS, "plan": PLAN, "session_context": SESSION}
syn["tool_facts"] = synthesizer.build_tool_facts(STEPS)
syn["structured_facts"] = synthesizer.extract_structured_facts(STEPS)
with override_settings(AGENTS_SYNTHESIZER_MAX_ITEMS=4):
    syn["structured_facts_max_4"] = synthesizer.extract_structured_facts(STEPS)
syn["verification_summary"] = synthesizer.build_verification_summary(STEPS)
with override_settings(AGENTS_RESPONSE_LANGUAGE="auto"):
    syn["user_prompt"] = synthesizer.build_synthesizer_user_prompt(
        goal="¿Qué hay \"aquí\"?", agent_name="demo", agent_profile="rich", plan=PLAN, step_outputs=STEPS,
        session_context=SESSION, language="es")
    syn["user_prompt_plain"] = synthesizer.build_synthesizer_user_prompt(
        goal="g", agent_name="a", agent_profile="compact", plan={"steps": []}, step_outputs=[])
    syn["languages"] = [[req, default, None] for req, default in [
        ("", "auto"), ("", ""), ("", "es"), ("en-GB", "es"), ("Klingon", "es"), ("pt_BR", "auto"), (" AUTO ", "es"),
        ("", "Deutsch"), ("FR", ""), ("eu", "")]]
for row in syn["languages"]:
    with override_settings(AGENTS_RESPONSE_LANGUAGE=row[1]):
        row[2] = synthesizer.answer_language(row[0])
out["synthesizer"] = syn

# ── Evals ──────────────────────────────────────────────────────────────────
EVAL_PLAN = {"steps": [
    {"id": "s1", "type": "tool", "name": "spatial.query_layer", "args": {"layer": "arquetas", "filters": {"codigo": "AR-0042", "n": [1, 2.5]}}},
    {"id": "s2", "type": "tool", "name": "spatial.nearby", "depends_on": ["s1"],
     "args": {"layer": "portales", "point": "$step:s1.data.items.0.centroid", "radius_m": 50, "include_geom": True, "tag": "x'y"}},
    {"type": "final"},
]}
EXPECTS = [
    {},
    {"tools": ["spatial.query_layer", "spatial.nearby"], "tools_include": ["spatial.nearby"], "tools_forbid": ["spatial.summary"],
     "layers": ["arquetas", "portales"], "min_tool_steps": 2, "max_tool_steps": 3,
     "args": [{"tool": "spatial.nearby", "path": "radius_m", "equals": 50}, {"tool": "spatial.nearby", "path": "radius_m", "min": 10, "max": 100},
              {"tool": "spatial.query_layer", "path": "filters.codigo", "equals": "AR-0042"}, {"tool": "spatial.nearby", "path": "limit", "exists": False}]},
    {"tools": ["spatial.nearby"], "tools_include": ["spatial.intersects"], "tools_forbid": ["spatial.query_layer"], "layers": ["tramos"],
     "max_tool_steps": 1, "min_tool_steps": "5",
     "args": [{"tool": "spatial.nearby", "path": "radius_m", "equals": 100}, {"tool": "spatial.nearby", "path": "radius_m", "max": 20},
              {"tool": "spatial.nearby", "path": "radius_m", "min": 60.5}, {"tool": "spatial.nearby", "path": "point.lon"},
              {"tool": "spatial.buffer", "path": "buffer_m"}, {"tool": "spatial.nearby", "path": "tag", "equals": "z"},
              {"tool": "spatial.nearby", "path": "tag", "min": 1}, {"tool": "spatial.nearby", "path": "include_geom", "exists": False},
              {"tool": "spatial.query_layer", "path": "filters.n.1", "equals": 2.5}, {"tool": "spatial.query_layer", "path": "filters.n.5"},
              {"tool": "spatial.query_layer", "path": "filters", "equals": {"codigo": "AR-0042"}},
              {"tool": "spatial.nearby", "path": "radius_m", "equals": 50.0}, {"tool": "spatial.nearby", "path": "include_geom", "equals": 1}]},
    {"layers_forbid": ["tramos"], "values": ["AR-0042", 50, 2.5, 1.0]},
    {"layers_forbid": ["arquetas", "portales"], "values": ["AR-0042", "cto", 51, "50"]},
]
out["score_plan"] = {"plan": EVAL_PLAN, "cases": [{"expect": e, "failures": score_plan(EVAL_PLAN, e)} for e in EXPECTS]}
RESULTS = [
    {"passed": True, "latency_ms": 100, "error": "", "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4}},
    {"passed": False, "latency_ms": 301, "error": "ValueError: x", "usage": {}},
    {"passed": True, "latency_ms": 250, "error": "", "usage": {"prompt_tokens": 7}},
]
out["summarize"] = [{"results": r, "summary": summarize(r)} for r in (RESULTS, RESULTS[:1], [])]

# ── Heuristics ─────────────────────────────────────────────────────────────
GOALS = [
    "Traza una ruta de red", "Busca puntos cercanos", "Optimiza la ruta con coste y penalizaciones",
    "Calcula la cobertura de servicio alcanzable en red", "Cuántos hay por tipo en la zona",
    "Dame la distribución por categoría", "Busca elementos en un radio de 100 metros",
    "Lista todos los elementos de la capa", "Analiza la canalización de fibra", "Dame los span de esta zona",
    "¿Qué tramos intersectan con parcelas? Resume también la zona", "Network analysis", "Recorre el grafo topológico",
    "¿Cuál es la zona de influencia de cada farola?", "Para cada incidencia, ¿cuál es la farola más cercana?",
    "¿Existen solapamientos entre los polígonos de zonificación?", "Dame un mapa de calor de la distribución espacial",
    "Fusiona las parcelas del mismo propietario y mide la superficie total", "Hola", "", "ÁÉÍ ñ Ü — 100% «test» ﬁn",
    "Depura el fallback del replan con estadísticas de densidad", "¿Qué hay en el entorno? Dame un resumen general",
    "Añade atributo de la zona a cada árbol", "Inventario y registros de la capa de contenedores",
]
ALLOW = ["spatial.network_trace", "spatial.query_layer", "spatial.context_pack"]
PLAN_H = {"steps": [{"type": "tool", "name": "spatial.network_trace", "args": {"layer": " demo_lines ", "x": {"source_layer": "a"}},
                     "success_criteria": {"path": "data.path_found", "equals": True}, "can_replan": True}, {"type": "final"}]}
out["heuristics"] = [{
    "goal": g,
    "normalized": normalize_goal(g),
    "keywords": goal_keywords(g),
    "signature": build_goal_signature(g),
    "domain": classify_goal_domain(g),
    "domain_with_tools": classify_goal_domain(g, ["spatial.count_within"]),
    "initial": select_initial_tools(g),
    "initial_allow": select_initial_tools(g, ALLOW),
    "fallback": select_fallback_tools(g, None),
    "fallback_failed": select_fallback_tools(g, "spatial.network_trace"),
    "fallback_allow": select_fallback_tools(g, "spatial.nearby", ALLOW),
    "analysis": infer_analysis_types(g, PLAN_H, ["spatial.network_trace", "spatial.buffer", "utils.ping"]),
    "analysis_plain": infer_analysis_types(g, None, []),
    "strategy": recommend_strategy(g, [], None, None),
    "strategy_used": recommend_strategy(g, ["spatial.query_layer", "spatial.nearby"], {"counts": {"refuted": 0}}, [""], ALLOW),
    "strategy_refuted": recommend_strategy(g, ["spatial.intersects", ""], {"counts": {"refuted": 2}}, None),
    "strategy_error": recommend_strategy(g, ["spatial.measure"], {"counts": {}}, ["boom"], ALLOW),
} for g in GOALS]
out["infer_layers"] = infer_layers(PLAN_H, [
    {"resolved_args": {"source_layer": "demo_points", "layer": ""}, "data": {"target_layer": "demo_polygons", "items": [{"layer": "demo_lines"}, {"layer": 5}]}},
    {"data": None},
])
out["tool_sequence_signatures"] = [[t, tool_sequence_signature(t)] for t in ([], ["a", " b ", "", None], ["spatial.query_layer", "spatial.nearby"])]

# ── Number and text formatting ─────────────────────────────────────────────
FLOATS = [0.0, 1.0, -1.0, 0.1, 0.25, 0.35, 2.5, 2.675, 0.5, 1.5, 999.5, 1234.56789012, 1234567.891, -1234.5, 123456789012345.6,
          1e15, 1e16, 1.5e16, 1e-4, 1e-5, 1.5e-7, 5e-324, 1.7976931348623157e308, 1 / 3, 2 / 3, 100.0, 37.0, -6.055, 0.000001, 1e22,
          123456.5, 0.045, 1.005, 8.345, 1000000.0, 0.99999995, 12.3, 45.6]
out["formatting"] = [{
    "x": x, "repr": repr(x), "json": json.dumps(x), "f1": f"{x:.1f}", "f4": f"{x:.4f}", "f5": f"{x:.5f}",
    "c0": f"{x:,.0f}", "c1": f"{x:,.1f}", "round6": round(x, 6), "round4": round(x, 4),
} for x in FLOATS]
VALUES = [None, True, False, 0, 7, -3, 2.0, "text", "it's", 'say "hi"', "both ' and \"", "tab\tnl\n\\ ñ €", "",
          [1, 2.5, "a", None, [True]], {"a": 1, "b": {"c": [1.0, "x"]}, "ñ": None}, [], {}]
out["python_text"] = [{"value": v, "str": str(v), "repr": repr(v),
                       "compact": json.dumps(v, ensure_ascii=False, separators=(",", ":")),
                       "spaced": json.dumps(v, ensure_ascii=False)} for v in VALUES]

with open(os.path.join(os.path.dirname(os.environ["GOLDEN_OUT"]), "tools_catalog.json"), "w", encoding="utf-8") as fh:
    json.dump(export_tools_catalog(), fh, ensure_ascii=False, indent=1)
with open(os.environ["GOLDEN_OUT"], "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print("golden written:", os.environ["GOLDEN_OUT"])
