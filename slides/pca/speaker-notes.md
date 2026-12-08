# Speaker notes: PCA deck

## Keep this straight: one recipe, three examples

| | A patch is described by | Numbers per patch (D) | Patches (N) | b₁ keeps | For 90 % |
| --- | --- | --- | --- | --- | --- |
| Example 1 (slides 3–8) | average red, average blue | 2 | 360 | 95 % | 1 component |
| Example 2 (slides 9–11) | all pixels, 64 × 64 × 3 | 12,288 | 6,474 | 50 % | 548 |
| Example 3 (slide 12) | Virchow2 features | 2,560 | 7,602 (one slide) | 32 % | 69 |

- The percentages differ because the **input** differs. PCA is the same each time.
- "Spread" always means variance. **Spread kept = (λ₁ + … + λ_M) / (λ₁ + … + λ_D)**: the
  eigenvalues of the kept axes over the sum of all eigenvalues. That sum is the total spread,
  which also equals the sum of the variances of the original numbers (836 + 996 = 1,832 in
  example 1, and 1,739 / 1,832 = 95 %).
- Every slide carries a red "Example n" line under its title. Point at it when you switch.

## Slide by slide

2. **Why.** A patch is 150,528 pixel values; Virchow2 turns it into 2,560 features. Too many axes
   to look at, and many are redundant. PCA finds a few new axes that keep most of the information.
3. **Idea.** Start with the simplest description: two numbers per patch. The cloud is almost a
   line, so one number (position along the line) nearly replaces two.
4. **Recap.** μ is the centre. S holds the spread of each feature (diagonal) and how they move
   together (off-diagonal). Total spread = sum of the diagonal.
5. **View 1.** Project onto a direction b: each patch becomes one number z. Its spread is bᵀSb.
   Three directions keep 5 %, 46 %, 95 %. The best one is the eigenvector with the largest
   eigenvalue, and the spread along it is that eigenvalue.
6. **View 2.** Rebuild each patch from z; the dashed part is lost. Right-angled triangle:
   distance to the mean² = kept² + lost². The distance does not depend on the line, so the line
   that keeps most also loses least. 1,832 = 1,739 + 93.
7. **Recipe.** Centre, covariance, eigenvectors, project. This is everything they do by hand later.
8. **Result of example 1.** PCA has now been run. Every patch has new coordinates z₁ (along b₁)
   and z₂ (along b₂). Sorting by z₁ goes dark → pale, by z₂ purple → pink. b₁ = (0.67, 0.74) is
   "about equal parts red and blue", i.e. brightness; b₂ is "more red than blue".
9. **Example 2 starts.** Same patches, now described by all their pixels. They are shrunk from 224
   to 64 pixels only to keep the computation small (150,528 → 12,288 numbers). A direction b has
   one entry per input number, so here it has 12,288 entries and can be drawn as a picture:
   b₁ is flat (brightness), b₂ and b₄ are top–bottom and left–right gradients, b₃ and b₅ are
   colour shifts, later ones are finer patterns. Slide 8 showed patches *sorted along* an axis;
   this slide shows the axes *themselves*.
10. **How many components.** Left: eigenvalues, sorted (log scale). Right: spread kept as we add
    components. b₁ keeps only 50 % because 12,288 numbers vary in many more independent ways
    than 2. Fine texture needs hundreds of components.
11. **Rebuild.** Each patch is stored as M numbers (its z's) in total; colour is included because
    every component is a colour image. 1,000 numbers are 8 % of 12,288. The patches come from
    cases PCA was not fitted on. (μ and B are shared by all patches and stored once.)
12. **Example 3.** What we actually use: Virchow2 features. PCA on the 7,602 patches of one slide,
    keep 3 components (58 %), show them as red, green, blue. Dense liver cells, fibrous tissue
    and tissue edges get different colours without labels.
13. **Table.** Say the sentence at the top of these notes.
14. **Keep in mind.** Linear only; biggest spread is not always what matters (stain, not disease);
    standardise mixed units; fit on training data only.
15. **Exercise.** Result: μ = (4, 4), S = [[5, 3], [3, 5]], λ = 8 and 2, b₁ = (1, 1)/√2, 80 % kept.

## Why the eigenvector is the best direction (backup slide 17)

1. Turn b once around and measure the spread kept: the curve peaks at b₁, bottoms out at b₂.
2. Along an eigenvector, S only stretches: S b₁ = λ₁ b₁. So b₁ᵀ S b₁ = λ₁ b₁ᵀb₁ = λ₁.
3. b₁ and b₂ are perpendicular (S is symmetric), so any direction is
   b = cos θ · b₁ + sin θ · b₂, where θ is the angle between b and b₁.
4. Plug in: bᵀSb = λ₁ cos²θ + λ₂ sin²θ. The mixed terms vanish because b₁ᵀb₂ = 0.
5. cos²θ + sin²θ = 1, so this is a weighted average of λ₁ and λ₂. An average never exceeds its
   largest value, and equals it only when all weight is on it: θ = 0, b = b₁.

In one sentence: every direction is a blend of the eigenvectors, its spread is the same blend of
the eigenvalues, and a blend is largest when it is purely the largest ingredient.

## Likely questions

- **1/N or 1/(N−1)?** The book uses 1/N, scikit-learn 1/(N−1). Same directions, same percentages.
- **Why are the axes perpendicular?** S is symmetric; symmetric matrices have perpendicular eigenvectors.
- **Sign of b?** b and −b are the same axis. Only the sign of z flips.
- **Is example 3 comparable to example 2?** Not strictly: one slide versus 324 slides.
- **Do the colours on slide 12 have fixed meanings?** No. They are the first three components of
  that one slide; another slide gives other colours.
