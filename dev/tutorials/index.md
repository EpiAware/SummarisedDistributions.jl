# Tutorials

These pages are for people who have summaries from published studies and know some Julia. You don't need to have used the other EpiAware packages.

## Set up

Each page names the packages it loads. The docs environment of the repository has them all, at versions that work together:

```sh
git clone https://github.com/EpiAware/SummarisedDistributions.jl
cd SummarisedDistributions.jl
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs
```

## Where to start

[Estimating a delay from published studies](/tutorials/studies#studies) fits a delay to a table of means and standard deviations.

[Quartiles, or a mean and an sd?](/tutorials/quartiles#quartiles) shows how much each says about a delay with a long tail.

For more:
- Full interface: [Public API](/lib/public#public-api).

- What the score assumes: [What it assumes](/index#What-it-assumes).

- Problems and questions: open an issue on the [GitHub repository](https://github.com/EpiAware/SummarisedDistributions.jl).
