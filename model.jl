using Gen: @gen, normal, simulate, get_retval
using JSON
using MuJoCo: load_model, init_data, reset!, step!
using Statistics: mean

const EXPERIMENT_SCENES = joinpath(@__DIR__, "experiment", "scenes.json")
const TIMESTEP = 0.006
const STEPS = 300
const NO_NOISE = (0.0, 0.0, 0.0)

function bounds(block)
    x, z, w, h, angle = block
    dx = (abs(cos(angle)) * w + abs(sin(angle)) * h) / 2
    dz = (abs(sin(angle)) * w + abs(cos(angle)) * h) / 2
    return (left=x - dx, right=x + dx, bottom=z - dz, top=z + dz)
end

function above_target(blocks, target)
    above = falses(length(blocks))
    footprints = bounds.(blocks)
    above[target] = true
    for i in sortperm(getindex.(blocks, 2))
        above[i] && continue
        upper = footprints[i]
        above[i] = any(eachindex(blocks)) do j
            lower = footprints[j]
            above[j] && blocks[j][2] < blocks[i][2] &&
                min(upper.right, lower.right) > max(upper.left, lower.left) &&
                upper.bottom - lower.top <= 0.04
        end
    end
    return above
end

function build_tower(scene) # for translating scene into temp mj model
    blocks = [Tuple(Float64.(b)) for b in scene["blocks"]]
    target = scene["target"]
    supported = above_target(blocks, target)
    keep = filter(!=(target), eachindex(blocks))
    left, right = scene["table"]

    model = mktempdir() do dir
        path = joinpath(dir, "tower.xml")
        open(path, "w") do io
            println(io, """
                <mujoco>
                  <compiler angle="radian"/>
                  <option timestep="$TIMESTEP" iterations="30"/>
                  <default><geom type="box" condim="3" solref="0.018 0.9"/></default>
                  <worldbody>
                    <geom pos="$((left + right) / 2) 0 -0.09" size="$((right - left) / 2) 0.35 0.09"/>
                """)
            for i in keep
                x, z, w, h, angle = blocks[i]
                println(io, """
                    <body pos="$x 0 $z" euler="0 $(-angle) 0">
                      <joint type="slide" axis="$(cos(angle)) 0 $(-sin(angle))"/>
                      <joint type="slide" axis="$(sin(angle)) 0 $(cos(angle))"/>
                      <joint type="hinge" axis="0 -1 0"/>
                      <geom size="$(w / 2) 0.15 $(h / 2)" density="450"/>
                    </body>
                    """)
            end
            println(io, "</worldbody></mujoco>")
        end
        load_model(path)
    end
    kept = blocks[keep]
    solref = unsafe_wrap(Array, model.geom_solref, (2, Int(model.ngeom)))
    return (; model, data=init_data(model), solref, supported=supported[keep],
        heights=getindex.(kept, 2), fall_heights=-getindex.(kept, 4) ./ 2)
end

@gen function uncertainty(n) #csm stuff!
    position = [{(:position, i)} ~ normal(0, 1) for i in 1:n]
    removal = [{(:removal, i)} ~ normal(0, 1) for i in 1:n]
    collision = {:collision} ~ normal(0, 1)
    {:friction} ~ normal(0, 1)
    return (; position, removal, collision)
end

function sim!(tower, friction, scales, noise)
    (; model, data, solref, supported, heights, fall_heights) = tower
    position_scale, removal_scale, collision_scale = scales
    reset!(model, data)
    model.geom_friction[:, 1] .= clamp(friction, 0.03, 1.5)
    solref[2, :] .= clamp(0.9 * exp(collision_scale * noise.collision), 0.25, 2.0)
    qpos, qvel = data.qpos, data.qvel
    for i in eachindex(heights)
        qpos[3i - 2] = position_scale * noise.position[i]
        if supported[i]
            qvel[3i - 2] = removal_scale * noise.removal[i]
        end
    end
    for _ in 1:STEPS
        step!(model, data)
    end
    return mean(heights[i] + qpos[3i - 1] < fall_heights[i] for i in eachindex(heights))
end

function predictions(towers, noise, friction, scales)
    deterministic = all(iszero, scales)
    estimates = Vector{Float64}(undef, length(towers))
    Threads.@threads for i in eachindex(towers, noise)
        tower, draws = towers[i], noise[i]
        estimates[i] = deterministic ? sim!(tower, friction, scales, first(draws)) :
            mean(sim!(tower, friction, scales, draw) for draw in draws)
    end
    return estimates
end

function sample_noise(towers, repeats)
    return [[get_retval(simulate(uncertainty, (length(tower.heights),)))
        for _ in 1:repeats] for tower in towers]
end
