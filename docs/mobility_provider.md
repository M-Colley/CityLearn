# External mobility providers

A mobility provider lets a simulator such as SUMO decide where and when electric vehicles park. CityLearn settles each interval’s charging and discharging energy. The provider can use the resulting energy and state of charge (SOC) to inform the next routing or parking decision.

[Versão portuguesa](pt/mobility_provider.md)

## Configuration

CityLearn uses the charger schedule file by default. In a static topology, set `"charger_simulation": {"source": "external"}` on each charger the provider should control. Give each charger a unique ID and each vehicle a name in `electric_vehicles_def`. Set `"external": true` on vehicles whose SOC the provider tracks during driving. CityLearn applies charging and standby loss to these vehicles and skips random driving SOC drift.

Assign the integration object to `env.mobility_provider` before `env.reset()`. Passing `mobility_provider` to the `CityLearnEnv` constructor also calls the provider during the constructor's reset.

## Control step

| Callback | When it runs |
|---|---|
| `reset(env)` | After CityLearn resets buildings and EVs and before it associates chargers for step 0. |
| `update(env, time_step)` | After CityLearn settles the previous interval and before it associates chargers and builds observations for the new interval. |
| `finalize(env)` | Optional. Reads the final interval’s settled energy and SOC after the terminal transition. |

The first two callbacks can write through `env.mobility`. The terminal callback has read access. `step_many()` follows the same lifecycle as individual steps.

## Charger state and feedback

| Method | Meaning |
|---|---|
| `connect(charger_id, ev_id, ...)` | Connects a vehicle to a charger. |
| `incoming(charger_id, ev_id, arrival_steps=..., soc_on_arrival=...)` | Reports an expected arrival. If this EV was connected to the charger, its session ends. |
| `away(charger_id)` | Clears the charger. Use this before assigning its connected EV to a different charger. |
| `set_vehicle_soc(ev_id, soc)` | Sets a vehicle’s SOC between charging sessions. |
| `vehicle_soc(ev_id)` | Reads the battery SOC at the callback boundary as a fraction between 0 and 1. |
| `charger_energy_kwh(charger_id)` | Reads signed AC energy settled in the last finished interval. Positive values are charging. |
| `charger_power_kw(charger_id)` | Reads the average AC power over the last finished CityLearn interval. |

A connection persists until a provider write releases or replaces it. Arrival and departure countdowns decrease to zero. The provider controls when a vehicle disconnects. The `external_charger_ids`, `external_vehicle_ids` and `vehicle_ids` properties list the known identifiers.

At the start of a session, `connect(..., soc=...)` can supply arrival SOC. Otherwise, CityLearn uses the vehicle’s current SOC. `departure_steps` and `required_soc` set the departure forecast and target. An optional `session_id` distinguishes consecutive sessions for the same EV and charger. `connected_seconds` sets how long power flows within the current interval. `discharge_soc_floor` sets a session-specific discharge limit. When the electrical service limits charger power, it uses the power during the connection. Outage supply and demand use the energy transferred during that connection. The provider reads average power over the full control interval.

The controller sees the usual charger observations after association, and the entity interface shows vehicle SOC while connected. The provider can read a vehicle’s SOC while it is away.

## Evaluation

CityLearn’s business-as-usual reference replays the observed connections and applies the provider’s recorded SOC changes to its own charging history. This comparison holds the observed mobility fixed. For a counterfactual that lets a different charging policy change routing or parking, run a separate live SUMO episode with that policy.

## Example

```python
class Provider:
    def reset(self, env):
        env.mobility.connect("charger_1_1", "EV_1", soc=0.4, departure_steps=2)

    def update(self, env, time_step):
        if time_step == 2:
            env.mobility.away("charger_1_1")
            soc = env.mobility.vehicle_soc("EV_1")
            env.mobility.set_vehicle_soc("EV_1", max(0.0, soc - 0.1))
        elif time_step == 3:
            env.mobility.connect("charger_2_1", "EV_1", connected_seconds=450)


env.mobility_provider = Provider()
observations, info = env.reset()
```

The example assumes a 900-second control interval and two external chargers. The [SUMO reference adapter](https://github.com/M-Colley/mobility-energy-cosim) implements the provider lifecycle with an external simulator.
