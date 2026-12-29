# Compile the README's first calls when the package is precompiled, so they
# run quickly the first time.
@setup_workload begin
    table = (mean = [3.2, 2.9], sd = [1.7, missing])
    @compile_workload begin
        for law in (LogNormal(1.0, 0.5), Gamma(2.0, 1.5))
            study = summarised(law; n = 40)
            logpdf(study, (mean = 3.2, sd = 1.7))
            studies = summarised(law; n = [40, 80])
            logpdf(studies, table)
            rand(Xoshiro(1), studies)
            quartiles = (q25 = 2.0, median = 2.8, q75 = 3.9)
            logpdf(study, quartiles)
            sprint(show, studies)
        end
        logpdf(
            summarised(Poisson(3.0); n = 40),
            (q25 = 2.0, median = 3.0, q75 = 4.0)
        )
    end
end
