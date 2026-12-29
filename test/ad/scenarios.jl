# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g. `julia
# test/ad/runtests.jl enzyme_reverse`). Harness wiring lives in the managed
# `setup.jl`; the SCENARIOS come from the package's own `ADFixtures`
# registry. This starter seed covers every backend the kit knows about; add
# or trim backends and categories to match the package afterwards.

# A mean the law cannot give scores -Inf, and the gradient is finite and never
# NaN, so that a sampler moves on.
@testsnippet NoChance begin
    using ADFixtures: ADFixtures, impossible_means
    using DifferentiationInterface: value_and_gradient

    function test_no_chance(name)
        listed = ADFixtures.backends()
        backend = only(b.backend for b in listed if b.name == name)
        (; model, impossible) = impossible_means()
        value, gradient = value_and_gradient(model, backend, impossible)
        @test value == -Inf
        @test all(isfinite, gradient)
        return nothing
    end
end

@testitem "ForwardDiff gradients (marginal)" tags = [:ad, :forwarddiff] setup = [ADHelpers, NoChance] begin
    test_working_backend("ForwardDiff")
    test_no_chance("ForwardDiff")
end

@testitem "ReverseDiff (tape) gradients (marginal)" tags = [:ad, :reversediff] setup = [ADHelpers, NoChance] begin
    test_working_backend("ReverseDiff (tape)")
    test_no_chance("ReverseDiff (tape)")
end

@testitem "ReverseDiff (compiled) gradients (marginal)" tags = [:ad, :reversediff_compiled] setup = [ADHelpers, NoChance] begin
    test_working_backend("ReverseDiff (compiled)")
    test_no_chance("ReverseDiff (compiled)")
end

@testitem "Enzyme forward gradients (marginal)" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers, NoChance] begin
    test_working_backend("Enzyme forward")
    test_no_chance("Enzyme forward")
end

@testitem "Enzyme reverse gradients (marginal)" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers, NoChance] begin
    test_working_backend("Enzyme reverse")
    test_no_chance("Enzyme reverse")
end

@testitem "Mooncake reverse gradients (marginal)" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers, NoChance] begin
    test_working_backend("Mooncake reverse")
    test_no_chance("Mooncake reverse")
end

@testitem "Mooncake forward gradients (marginal)" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers, NoChance] begin
    test_working_backend("Mooncake forward")
    test_no_chance("Mooncake forward")
end

@testitem "A compiled tape follows the model to new parameters" tags = [
    :ad, :reversediff_compiled,
] begin
    using ADFixtures: scenarios
    using DifferentiationInterface: unwrap
    using ForwardDiff: ForwardDiff
    using ReverseDiff: ReverseDiff

    for s in scenarios()
        fixed = map(unwrap, s.contexts)
        target(θ) = s.f(θ, fixed...)
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(target, s.x))
        for θ in (s.x, 0.8 .* s.x .+ 0.1, 1.1 .* s.x .- 0.2)
            g = ReverseDiff.gradient!(similar(θ), tape, θ)
            @test g ≈ ForwardDiff.gradient(target, θ) rtol = 1.0e-6
        end
    end
end
