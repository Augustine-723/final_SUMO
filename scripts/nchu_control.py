"""Baseline requests shared by research evaluation and safety regression."""
def baseline_action(env, controller):
    group = env.signal.phase // 4
    if controller == 'replay':
        return 0  # The finite replay deliberately ignores vehicle requests.
    if controller == 'fixed':
        switch = env.signal.elapsed >= 20
    elif controller == 'actuated':
        demand = [sum(env.research.snapshot[a]['queue'] for a in arms) for arms in env.signal.arms]
        for vehicle in env.conn.edge.getLastStepVehicleIDs('P_in'):
            if env.conn.vehicle.getSpeed(vehicle) < 0.1:
                destination = env.conn.vehicle.getRoute(vehicle)[-1]
                demand[0 if destination == 'E_out' else 1] += 1
        switch = demand[1-group] > demand[group]
    else:
        raise ValueError('Unknown baseline controller')
    return 1-group if switch else group
