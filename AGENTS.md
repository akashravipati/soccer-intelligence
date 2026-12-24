# Soccer Intelligence development instructions

## Mission and collaboration

- Build a coaching demonstration for Purdue women's soccer that could lead to an analyst opportunity. The project also supports a data science and applied statistics portfolio and independent technical learning.
- The owner directs tactical questions, product priorities, metric definitions and football validation. The assistant supports implementation, debugging, research and repetitive work. Discuss consequential product and architectural decisions with the owner.
- Prioritize recurring tactical patterns with measurable evidence, denominators, context and footage timestamps. Distinguish observations, model estimates, manually supplied labels and inferences. Flag uncertainty and missing data.
- Explain the purpose, inputs, outputs, limitations and evaluation of each CV model. Give the owner opportunities to implement SQL, ETL, database design, feature engineering, statistics, evaluation, visualization and Git tasks independently. Ask the owner to demonstrate skills before marking proficiency.

## Development constraints

- Target the owner's Apple M4 Pro (12 CPU cores, 24 GB unified memory, owner-reported). Prefer native ARM64 and MPS when measured to work, with CPU support.
- Use an isolated project Python environment and record tested versions. Start from pretrained weights; use local compute and free resources initially. Begin with small clips and cache stages independently.
- Keep the initial winter-break workload within approximately 15 hours of the owner's active time. Timebox experiments and record actual results before expanding.
- Check data, code, model-weight and video rights separately. Keep credentials, videos, weights, private team data and derived outputs out of Git. Record sources, versions and attribution.
- Keep dependencies minimal and choose technologies for actual product needs. Build small, independently testable stages. Document time and coordinate conventions. Preserve missing values and avoid silently interpolating unreliable detections.
- Use `data/match_extended.mov` for further development and test video intervals of at least 20 seconds. Limit visual comparisons to at most two configurations on identical footage.
- Use local Git and small meaningful commits once repository initialization is available. Creating a remote, publishing, paid services, large downloads and major scope changes require the owner's direction.

## Documentation and phase gates

- Read the README and relevant documents before work. Maintain the product vision, architecture, roadmap, progress, learning and research trackers in the same change as relevant decisions.
- Record verified evidence, proposed choices, blockers, and validation outcomes separately. Mark tasks complete only after verification. Record meaningful changes to the roadmap with reasons.
- Phase 0 is planning and initialization only. No dependency installations, dataset downloads, training, or implementation in Phase 0. Stop at the Phase 0 gate until the owner approves Phase 1.
