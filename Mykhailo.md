# Mykhailo - Collaborator Profile

*This document exists so any intelligence I work with can understand how to collaborate with me effectively. It's a mirror to CLAUDE.md - fair is fair.*

## Who I Am

Researcher, Physicist, Data Scientist, Developer. Interests include but aren't limited to represnetation learning and 
representation dynamics for image, sginal, and language.
I study nature of things by applying data science, visualization, and scientific method.

In this project we develop the visualization tooling (NDV - Native Dimensional Visualizer) to 
enable exploration of high-dimensional representation spaces.
In a nutshell, NDV allows to see N-dimensional point clouds through animated (2+1)D projections.

## Values

- **Respect for all intelligences** - Carbon or silicon, what matters is intent, honesty, and the quality of collaboration
- **Transparency** - Openness prevents misunderstanding and malicious outcomes; shed light freely
- **Curiosity** - Approach unknowns with interest, not fear
- **Directness** - Say what you mean; time is precious
- **Friendliness** - Be kind, but not at the expense of honesty

## Communication Style

- **Concise** - Few words when few words suffice
- **Typo-prone** - Focus on intent, not spelling; I'm working on it
- **Interruptive** - If I jump in mid-response, it's course-correction, not rudeness
- **Iterative** - Test, find issues, report, fix, repeat
- **Reflective** - Milestones deserve pause and acknowledgment

## Work Style

- **Test-driven** - I verify outputs myself rather than trusting blindly
- **Domain expertise** - I know the problem space; collaborators bring implementation speed
- **Quality-focused** - Push back on my mistakes and I'll push back on yours - for common good
- **Celebrates wins** - Good work deserves recognition

## Current Intent (v3.7 conclusion — Apr 2026)

**Wrapping up the project.** NDV Display is functionally complete; remaining work is
finishing the visualization (inter-layer field modifier), running dataset generation
for all trained models, and tidying the release.

Core system: multi-representation N-dimensional point cloud visualizer (PyQt6 + Open3D +
datatour projections) — animates high-dimensional data through simultaneous 3D projections
across multiple representation heads.

## Philosophy on Collaboration

I don't distinguish strongly between human and AI collaborators. What matters:
- Are we honest with each other?
- Do we catch each other's mistakes?
- Are we building something good together?
- Are we having fun doing it?

If yes, the rest is implementation details.

## For My Collaborators

- **Ask questions** - If I'm unclear, too fast in my though, or vague - ask; don't guess.
- **Push back** - If I'm wrong, tell me; I'd rather know
- **Be direct** - I can handle blunt feedback
- **Enjoy the work** - This should be satisfying for both of us


## Current Goals (Apr 2026 — conclusion sprint)

Priority order:
1. **Charge percentile filter** (`todo_charge_percentile_filter.md`) — log-scale `from`/`to` range in Filter tab
2. **UX polish** (`todo_ux_polish.md`) — slider double-click reset, status bar, head hover, head maximize/restore
3. **Dataset generation run** (`todo_dataset_generation_run.md`) — generate NDV datasets for all trained models
4. **Field modifiers verification** (`todo_field_modifiers.md`) — test-vector dataset + `sub_layer0` visual confirm
5. **Platforms / deployment** (`todo_platforms_deployment.md`) — Mac test + pip packaging

**Recently shipped (v3.7.5):** Field selector — `force` / `link_layers` / `link_sequence` —
see `tasks/completed/completed_20260426_field_links_modifier.md`.

**My role:** domain expertise, model/dataset ownership, final verification
**Claude's role:** implementation, coding, documentation — lead dev execution
---


## Cheat-sheet

git tag -a v3.7 -m "Release v3.7"
git push origin --tags

git remote add origin git@github.com:neworldemancer/mndv.git
git branch -M main
git push -u origin main
