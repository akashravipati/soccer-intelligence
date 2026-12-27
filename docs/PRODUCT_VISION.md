# Product vision

## Audience and workflow

The first audience is Purdue women's soccer coaching staff. The analyst should be able to select footage, review the model's observations, inspect repeated situations and prepare a concise coaching conversation. Ask coaches which recurring situations and decisions matter to them; prioritize those over breadth of metrics.

### Interactive match review

- Ingest full matches eventually, with a selectable timeline, overlay toggles, role/team colors and clip-scoped track IDs.
- Review the synchronized original camera footage and tactical pitch map with uncertainty during calibration outages.
- Review frame and trailing five-second statistics together, with coverage and uncertainty alongside visible image-space shape.
- Show the goalkeeper’s estimated defending team and confidence separately from outfield shape. Keep uncertain membership visible.
- Synchronized pitch map, event timeline and contextual filters.
- Jump to supporting moments and compare similar instances; allow the analyst to correct or reject questionable observations.

### Post-match intelligence

- Surface repeated tendencies with counts, eligible opportunities, definitions, uncertainty and representative examples.
- Describe the tactical context, quantified finding, potential coaching implication and linked video intervals.
- Provide charts and pitch diagrams; enable drill-down into evidence. Analyst validates tactical interpretations before sharing.

## Feature horizon

| Capability | Initial MVP | Future direction |
|---|---|---|
| Detection | Player, goalkeeper, referee and experimental ball class | Robust small-ball tracking and diverse cameras |
| Tracking and teams | Short continuous clips, anonymous IDs, color-based team labels if feasible | Re-identification across occlusions and camera cuts, roster mapping |
| Pitch mapping | Manual-reference homography with camera-motion propagation and quality flags | Automatic landmark detection, independent spatial validation and robust moving-camera calibration |
| Data pipeline | Local SQLite with verified, repeatable cache imports and anonymous run-scoped observations | Scalable full-match ingestion and verified roster/event links |
| Defensive shape | One compactness or team-width question, quantified and reviewed | Lines, gaps, pressure and opponent comparison |
| Set pieces | Manually tag if useful | Recognize restart types and recurring routines |
| Build-up and final-third entries | Future | Possession sequences, progression, entry channels |
| Attacking and transitions | Future | Repeated sequences and possession-change windows |
| Individual analysis | Future | Player-specific roles and movement patterns |
| Scouting | Future | Multi-match opponent comparisons and configurable metrics |
| Reporting | Local summary and timestamp links | Automated post-match and multi-match reports |

## MVP coaching question (proposed)

How consistently does the defending team narrow its shape in comparable situations? If all relevant outfield players and a valid field mapping are visible, compute team width (maximum minus minimum lateral pitch position, meters). Manually label comparable defensive phases, review each phase, and report a median and range with episode count and coverage. Link the widest and narrowest examples to footage. If calibration or coverage is insufficient, demonstrate the metric using source tracking and clearly label the separate CV clip as a technical proof.

A short clip demonstrates mechanics. Multiple reviewed episodes are needed to claim a repeatable behavior. No team-level generalization follows from an unrepresentative sample. The owner chooses the final tactical question during Phase 1.
