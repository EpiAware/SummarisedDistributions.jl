@testitem "It prints the call that builds it" begin
    using Distributions
    law = LogNormal(1.0, 0.5)
    shown(s) = sprint(show, s)
    @test shown(summarised(law; n = 40)) ==
        "summarised($law; n = 40): 1 study, 40 people"
    @test shown(summarised(law; n = [40, 80])) ==
        "summarised($law; n = [40, 80]): 2 studies, 120 people"
    @test shown(summarised([law, law]; n = [40, 80])) ==
        "summarised([$law, $law]; n = [40, 80]): 2 studies, 120 people"
    @test shown(summarised(law; n = fill(10, 50))) ==
        "summarised($law; n = [10, 10, 10, …]): 50 studies, 500 people"
end

@testitem "Errors say what to write" begin
    using Distributions
    law = Poisson(2.0)
    @test_throws "logpdf(law, value)" summarised(law; n = 1)
    @test_throws "logpdf(law, value)" summarised(law; n = [40, 1])
    @test_throws "whole number" summarised(law; n = 40.0)
    @test_throws "whole number" summarised(law; n = [40, missing])
    @test_throws "no studies" summarised(law; n = Int[])
    @test_throws "n = [40, 40]" summarised([law, law]; n = 40)
    @test_throws DimensionMismatch summarised([law, law]; n = [40])
    @test_throws "summarised(LogNormal(1.0, 0.5); n = 40)" summarised(
        2.0; n = 40
    )
    @test_throws "summarised(LogNormal(1.0, 0.5); n = 40)" summarised([1, 2])
end
