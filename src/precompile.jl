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
            sprint(show, studies)
        end
    end
end
