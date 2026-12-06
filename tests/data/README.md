# Test data

- `kungfu.jpg`: 960 px wide thumbnail of
  [Implementation of personal forms in Shaolin quan martial arts-2007-Photographer mustafa meraji 17.jpg](https://commons.wikimedia.org/wiki/File:Implementation_of_personal_forms_in_Shaolin_quan_martial_arts-2007-Photographer_mustafa_meraji_17.jpg)
  by Mostafa Meraji, released under CC0 1.0.
- `kungfu.pose.json`: the pose manikin estimated from `kungfu.jpg`. Regenerate
  it with `just regenerate-pose-fixture` after changing the pose format or
  backend.
- `kettlebell.mp4`: seconds 4–9 of
  [Kettlebell juggling flow by Taco Fleur.webm](https://commons.wikimedia.org/wiki/File:Kettlebell_juggling_flow_by_Taco_Fleur.webm)
  by Taco Fleur, scaled to 854x480 without audio. Licensed under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), like the
  original.
- `kettlebell.animation.json`: the animation manikin estimated from
  `kettlebell.mp4`, regenerated along with `kungfu.pose.json`.
