# Mykhailo - Collaborator Profile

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

## Current Intent (v3.7 Release - Jan 2026)

Building NDV Display: a multi-representation (several "heads") N-dimensional point cloud visualizer using PyQt6 + Open3D + datatour projections. 
Goal is to explore high-dimensional data through animated 3D projections simultaneosly in multiple representation heads.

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

## current goals
- NDV Display v3.7 release - see todo_3.7_release.md for details:
  + test
  + review docs
  - review code - compile todos for 3.7.1 patch
  - test on mac
  + clarify readme installation instructions
  - datasets saved to a folder:
	-dsname/
	|-nd.pckl : nd_dataset (see mndv_data)
	|-samples.pkl (see mndv_data)
	|-frames_info.pkl: dict frames_id->{'n_rot':n_rot, 'n_steps':n_steps, 'n_heads':n_heads}
	|-frames_{frames_id:05d}/
	 |-h{head_idx:03d}_center.pkl
	 |-...
	 |-h{head_idx:03d}_cube.pkl
	 |-...
	 .-...
	 
  - package for distribution?
---

*This document exists so any intelligence I work with can understand how to collaborate with me effectively. It's a mirror to CLAUDE.md - fair is fair.*

## Cheat-sheet

git tag -a v3.7 -m "Release v3.7"

git remote add origin git@github.com:neworldemancer/mndv.git
git branch -M main
git push -u origin main