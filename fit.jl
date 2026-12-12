include("model.jl")
using Gen: categorical, choicemap, generate
using Random: seed!, rand
using Statistics: quantile

const NOISE_SCALES = (0.025, 0.18, 0.45)
const FRICTION_GRID = 0.10:0.05:0.80
const FRICTION_PRIOR = fill(1 / length(FRICTION_GRID), length(FRICTION_GRID))
const DISTANCE_NOISE_GRID = (nothing, 256.0, 128.0, 96.0, 64.0, 48.0, 32.0, 24.0, 16.0, 12.0, 8.0, 4.0)
const BOOTSTRAPS = 200
const GROUPS = ("low", "high")

rmse(x, y) = sqrt(mean(abs2, x .- y))

function calibrate(features, observed, train)
    x, y = features[train, :], observed[train, :]
    magnitude = sum(abs2, x)
    slope = max(0.0, sum(x .* y) / magnitude) # no falls means no responsibility
    rating = clamp.(slope .* features, 0, 100)
    return (; rating, train_rmse=rmse(rating[train, :], y))
end

function predictor(scenes, repeats)
    towers = build_tower.(scenes)
    draws = sample_noise(towers, repeats)
    function predict(center, scales=NOISE_SCALES)
        reshape(predictions(towers, draws, center, scales), :, 1)
    end
    return predict
end

function read_sessions(path)
    if isfile(path)
        payload = JSON.parsefile(path)
        return payload isa AbstractVector ? payload : [payload]
    end
    files = filter(p -> startswith(basename(p), "tower-ratings-") && endswith(p, ".json"),
                   readdir(path; join=true))
    return JSON.parsefile.(files)
end

function participant_ratings(scenes, sessions)
    ratings = Matrix{Float64}(undef, length(scenes), length(sessions))
    for (j, session) in enumerate(sessions), (i, scene) in enumerate(scenes)
        rating = get(session["ratings"], scene["id"], nothing)
        ratings[i, j] = rating
    end
    return ratings
end

function write_report(name, report)
    directory = joinpath(@__DIR__, "results")
    mkpath(directory)
    path = joinpath(directory, "$name.json")
    open(io -> JSON.print(io, report, 2), path, "w")
    println("Saved ", path)
end

function simulation_features(study, repeats)
    predict = predictor(study["scenes"], repeats)
    csm = hcat(predict.(FRICTION_GRID)...) #save predictions to reuse
    deterministic = predict(study["reference"], NO_NOISE)
    assigned_fall = hcat([predict(study["ramp_friction"][g], NO_NOISE) for g in GROUPS]...)
    return (; csm, deterministic, assigned_fall)
end

function slide_distance(motion, angle, friction)
    acceleration = max(0.0, motion["gravity"] * (sind(angle) - friction * cosd(angle)))
    travel = motion["travel_scale"] * acceleration * motion["sample_time"]^2
    return min(motion["max_travel"], travel)
end

@gen function ramp_evidence(motion, angles, distance_noise)
    index = {:friction} ~ categorical(FRICTION_PRIOR)
    if !isnothing(distance_noise)
        for (i, angle) in enumerate(angles)
            expected = slide_distance(motion, angle, FRICTION_GRID[index])
            {(:distance, i)} ~ normal(expected, distance_noise)
        end
    end
end

function ramp_posteriors(study, distance_noise)
    motion = study["ramp_motion"]
    angles = study["ramp_angles"]
    return map(GROUPS) do group
        observations = choicemap()
        map(eachindex(angles)) do j
            angle = angles[j]
            distance = slide_distance(motion, angle, study["ramp_friction"][group])
            if !isnothing(distance_noise)
                observations[(:distance, j)] = distance
            end
            log_weights = map(eachindex(FRICTION_GRID)) do index #joint score per friction
                observations[:friction] = index
                _, weight = generate(ramp_evidence, (motion, angles[1:j], distance_noise), observations)
                weight
            end
            weights = exp.(log_weights .- maximum(log_weights))
            weights ./= sum(weights)
            (; angle, distance, weights)
        end
    end
end

function ramp_model(study, fixed_friction_predictions, distance_noise)
    posteriors = ramp_posteriors(study, distance_noise)
    weights = hcat(map(steps -> last(steps).weights, posteriors)...)
    centers = vec(sum(collect(FRICTION_GRID) .* weights; dims=1))
    return (; distance_noise, posteriors, centers, features=fixed_friction_predictions * weights)
end

function fit_distance_noise(candidates, observed, train)
    return argmin(m -> m.train_rmse,
        (merge(calibrate(candidate.features, observed, train),(; candidate.distance_noise, candidate.posteriors, candidate.centers)) for candidate in candidates))
end

rating_difference(ratings) = ratings[:, 2] .- ratings[:, 1]

function fit_experiment(study, sessions, features)
    scenes = study["scenes"]
    train = findall(s -> s["split"] == "train", scenes)
    test = findall(s -> s["split"] == "test", scenes)
    groups = map(g -> filter(s -> s["group"] == g, sessions), GROUPS)
    ratings = map(group -> participant_ratings(scenes, group), groups)
    observed = hcat(map(x -> mean(x; dims=2), ratings)...)
    candidates = [ramp_model(study, features.csm, noise) for noise in DISTANCE_NOISE_GRID]
    csm = fit_distance_noise(candidates, observed, train)
    expected_fall = only(c.features for c in candidates if c.distance_noise == csm.distance_noise)
    no_transfer = calibrate(first(candidates).features, observed, train)
    deterministic = calibrate(repeat(features.deterministic; outer=(1, 2)), observed, train)
    models = (; csm, no_transfer, deterministic)
    observed_delta = rating_difference(observed)
    scores = map(models) do model
        (; rmse=rmse(model.rating[test, :], observed[test, :]),
           difference_rmse=rmse(rating_difference(model.rating)[test], observed_delta[test]))
    end
    low, high = csm.centers
    difference = high - low
    bootstrap_interval = if all(r -> size(r, 2) >= 2, ratings)
        shifts = map(1:BOOTSTRAPS) do _
            resampled = map(ratings) do r
                n = size(r, 2)
                mean(r[:, rand(1:n, n)]; dims=2)
            end
            fit = fit_distance_noise(candidates, hcat(resampled...), train)
            fit.centers[2] - fit.centers[1]
        end
        quantile(shifts, [0.025, 0.975])
    end
    ramp = Dict(g => (; participants=length(group),
        coefficient=study["ramp_friction"][g], predicted_slide=mean(s["ramp_prediction"] for s in group),
        updates=steps) for (g, group, steps) in zip(GROUPS, groups, csm.posteriors))
    predicted_delta = rating_difference(csm.rating)
    trials = [(; id=scene["id"], split=scene["split"], kind=scene["kind"],
        observed_low=observed[i, 1], observed_high=observed[i, 2],
        observed_difference=observed_delta[i],
        assigned_fall=(low=features.assigned_fall[i, 1], high=features.assigned_fall[i, 2]),
        csm_fall=(low=expected_fall[i, 1], high=expected_fall[i, 2]),
        csm_rating=(low=csm.rating[i, 1], high=csm.rating[i, 2]),
        predicted_difference=(csm=predicted_delta[i], no_transfer=0.0, deterministic=0.0))
        for (i, scene) in enumerate(scenes)]
    friction = (; low, high, difference, distance_noise=csm.distance_noise, bootstrap_interval)
    return (; friction, scores, ramp, trials)
end

function main(args)
    repeats = parse(Int, get(args, 2, "100"))
    seed!(611)
    study = JSON.parsefile(EXPERIMENT_SCENES)
    settings = (; scales=NOISE_SCALES, grid=collect(FRICTION_GRID), sample_time=study["ramp_motion"]["sample_time"],
        prior=FRICTION_PRIOR)
    sessions = read_sessions(get(args, 1, joinpath(@__DIR__, "responses")))
    report = fit_experiment(study, sessions, simulation_features(study, repeats))
    write_report("experiment", (; synthetic=false, repeats, settings, report...))
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
