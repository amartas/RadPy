import numpy as np
import torch as tch
from ... import settings as stg

class NetworkLines:
    """
    The lines of the atomic data between two states of the network, in the
    sequence of their excitation entry in the rate matrix.  The line kernels
    read the lines in this sequence.

    Attributes
    ----------
    n_lines : int
    atomic_line : tch.Tensor
        (n_lines,) index of each line in the tensors of the atomic data.
    lower_state, upper_state : tch.Tensor
        (n_lines,) int32 state of the lower and of the upper level.
    entry_excitation, entry_deexcitation : tch.Tensor
        (n_lines,) int64 entries [upper state, lower state] and
        [lower state, upper state] of the rate matrix.
    """

    def __init__(self, layout, atomic_data):
        lower_state = layout.level_state[atomic_data.line_lower_level]
        upper_state = layout.level_state[atomic_data.line_upper_level]
        line = ((lower_state >= 0) & (upper_state >= 0)).nonzero(as_tuple=False).squeeze(1)
        lower_state, upper_state = lower_state[line], upper_state[line]
        layout.CheckPairs(lower_state, upper_state)
        entry_excitation = layout.Entry(upper_state, lower_state)
        order = tch.argsort(entry_excitation, stable=True)
        self.n_lines = int(order.numel())
        self.atomic_line = line[order].contiguous()
        self.lower_state = lower_state[order].to(tch.int32).contiguous()
        self.upper_state = upper_state[order].to(tch.int32).contiguous()
        self.entry_excitation = entry_excitation[order].contiguous()
        self.entry_deexcitation = layout.Entry(lower_state, upper_state)[order].contiguous()

class Layout:
    """
    The unknowns of the NLTE rate equations and the positions of the rates
    in the rate matrix.

    The unknowns are the states of the network.  Each level of an ion in the
    atomic data is one state, and an ion stage without levels in the data (a
    bare nucleus) is one state.  Each element has the consecutive ion stages
    from its lowest stage in the data through all stages that the Saha
    solve of the LTE operator permits.  The states of a stage are
    consecutive, in the sequence of their energy, so the ground state is
    first.  A stage is bare when it has no level with a statistical weight
    larger than zero.

    The rates of one cell are one array of n_entries values.  A stage with n
    states has a block of (n + 1)^2 values in the sequence [to, from].  The
    indices 0 .. n - 1 are the states of the stage, and the index n is the
    ground state of the next stage.  An ionization from each level goes to
    the ground state of the next stage, and a recombination comes from that
    ground state, so each rate of the network has one entry.

    Parameters
    ----------
    atomic_data : AtomicData
    stage_ions : tch.Tensor
        (n_elements, n_stages) ion of each stage of each element in the
        atomic data, or -1.
    stage_allowed : tch.Tensor
        (n_elements, n_stages) bool, the stages that can hold atoms.

    Attributes
    ----------
    n_states : int
        Number of states of the network.
    n_stages : int
        Number of stages of the network.
    n_blocks : int
        Number of elements of the network.
    n_entries, n_factor_entries : int
        Number of rate entries of one cell, and of entries of the LU factors
        of the excited states of all stages.
    state_level : tch.Tensor
        (n_states,) level of each state in the atomic data, or -1 for a
        stage without levels.
    level_state : tch.Tensor
        (n_levels,) state of each level, or -1 for a level that is not in
        the network.
    state_element, state_charge : tch.Tensor
        (n_states,) position of the element in the axis "elements", and ion
        stage (0 for the neutral atom).
    state_is_bare, state_is_ground : tch.Tensor
        (n_states,) bool.
    state_stage : tch.Tensor
        (n_states,) stage of each state.
    state_position : tch.Tensor
        (n_states,) position of each state in its stage.
    state_block : tch.Tensor
        (n_states,) element of the network of each state.
    state_parent : tch.Tensor
        (n_states,) ground state of the next stage, or -1 for a state of a
        bare stage and for a state of the last stage of an element.
    state_parent_weight : tch.Tensor
        (n_states,) statistical weight of that ground state (1 for a bare
        stage).
    element_column : tch.Tensor
        (n_blocks,) position of each element of the network in the axis
        "elements".
    """

    def __init__(self, atomic_data, stage_ions, stage_allowed):
        data = atomic_data
        device = data.device
        self.atomic_data = data
        self.device = device
        n_elements, n_stages_axis = stage_ions.shape
        self.n_stages_axis = int(n_stages_axis)
        self.n_elements_axis = int(n_elements)
        stage_ions_host = stage_ions.cpu().tolist()
        stage_allowed_host = stage_allowed.cpu().tolist()
        level_start = data.ion_level_start.cpu().tolist()
        level_energy = data.level_energy.cpu().numpy()
        level_weight = data.level_weight.cpu().numpy()

        state_level, state_element, state_charge, state_is_bare = [], [], [], []
        state_stage, state_position, state_block = [], [], []
        state_parent, state_parent_weight = [], []
        stage_n_states, stage_first_state = [], []
        stage_element_first_stage, stage_element_n_stages = [], []
        element_column, element_first_stage, element_n_stages = [], [], []
        element_first_state, element_n_states = [], []
        self._stage_of_ion = {}
        for element in range(n_elements):
            # The lowest stage of the element: its first ion in the data, or
            # its first permitted stage for an element without ions in the data
            first_charges = ([charge for charge in range(n_stages_axis)
                              if stage_ions_host[element][charge] >= 0]
                             or [charge for charge in range(n_stages_axis)
                                 if stage_allowed_host[element][charge]])
            if not first_charges:
                continue
            block = len(element_column)
            first_stage_of_element = len(stage_n_states)
            first_state_of_element = len(state_level)
            # Each stage is a tuple of these values:
            # 1. first state
            # 2. number of states
            # 3. True for a bare stage
            # 4. weight of the ground state
            stages_of_element = []
            charge = first_charges[0]
            while charge < n_stages_axis and stage_allowed_host[element][charge]:
                ion = stage_ions_host[element][charge]
                levels = (np.arange(level_start[ion], level_start[ion + 1]) if ion >= 0
                          else np.zeros(0, dtype=np.int64))
                first_state = len(state_level)
                if levels.size > 0:
                    levels = levels[np.argsort(level_energy[levels], kind="stable")]
                    is_bare = bool((level_weight[levels] <= 0.0).all())
                    ground_weight = float(level_weight[levels[0]])
                    state_level.extend(levels.tolist())
                else:
                    is_bare, ground_weight = True, 1.0
                    state_level.append(-1)
                n_states_stage = len(state_level) - first_state
                state_element.extend([element] * n_states_stage)
                state_charge.extend([charge] * n_states_stage)
                state_is_bare.extend([is_bare] * n_states_stage)
                state_stage.extend([len(stage_n_states)] * n_states_stage)
                state_position.extend(range(n_states_stage))
                state_block.extend([block] * n_states_stage)
                stages_of_element.append((first_state, n_states_stage, is_bare, ground_weight))
                self._stage_of_ion[(element, charge)] = len(stage_n_states)
                stage_n_states.append(n_states_stage)
                stage_first_state.append(first_state)
                stage_element_first_stage.append(first_stage_of_element)
                charge += 1
            n_stages_element = len(stages_of_element)
            stage_element_n_stages.extend([n_stages_element] * n_stages_element)
            for k, (first_state, n_states_stage, is_bare, _) in enumerate(stages_of_element):
                has_parent = not is_bare and k + 1 < n_stages_element
                if has_parent:
                    next_first_state, _, next_is_bare, next_weight = stages_of_element[k + 1]
                    parent = next_first_state
                    parent_weight = 1.0 if next_is_bare else max(next_weight, 1.0)
                else:
                    parent, parent_weight = -1, 1.0
                state_parent.extend([parent] * n_states_stage)
                state_parent_weight.extend([parent_weight] * n_states_stage)
            element_column.append(element)
            element_first_stage.append(first_stage_of_element)
            element_n_stages.append(n_stages_element)
            element_first_state.append(first_state_of_element)
            element_n_states.append(len(state_level) - first_state_of_element)

        def Long(values):
            return tch.tensor(values, device=device, dtype=tch.long)

        def Int32(values):
            return tch.tensor(values, device=device, dtype=tch.int32)

        self.n_states = len(state_level)
        self.n_stages = len(stage_n_states)
        self.n_blocks = len(element_column)
        self.state_level = Long(state_level)
        self.state_element = Long(state_element)
        self.state_charge = Long(state_charge)
        self.state_is_bare = tch.tensor(state_is_bare, device=device, dtype=tch.bool)
        self.state_stage = Long(state_stage)
        self.state_position = Long(state_position)
        self.state_block = Long(state_block)
        self.state_is_ground = self.state_position == 0
        self.state_parent = Long(state_parent)
        self.state_parent_weight = tch.tensor(state_parent_weight, device=device,
                                              dtype=stg.DTYPE)
        self.level_state = tch.full((data.n_levels,), -1, device=device, dtype=tch.long)
        is_level = self.state_level >= 0
        self.level_state[self.state_level[is_level]] = tch.arange(
            self.n_states, device=device)[is_level]
        # Statistical weight and excitation energy [eV] of each state.  A
        # stage without levels has one state with the weight 1
        level_of_state = self.state_level.clamp_min(0)
        self.state_weight = tch.where(is_level, data.level_weight[level_of_state],
                                      tch.ones_like(self.state_parent_weight)).contiguous()
        self.state_energy = tch.where(is_level, data.level_energy[level_of_state],
                                      tch.zeros_like(self.state_parent_weight)).contiguous()
        # Arrays of the stage solve kernel
        self.stage_n_states = Int32(stage_n_states)
        self.stage_first_state = Int32(stage_first_state)
        self.stage_element_first_stage = Int32(stage_element_first_stage)
        self.stage_element_n_stages = Int32(stage_element_n_stages)
        self.element_column = Long(element_column)
        self.element_first_stage = Int32(element_first_stage)
        self.element_n_stages = Int32(element_n_stages)
        self.element_first_state = Int32(element_first_state)
        self.element_n_states = Int32(element_n_states)
        n_states_of_stage = self.stage_n_states.long()
        block_size = (n_states_of_stage + 1) ** 2
        factor_size = (n_states_of_stage - 1) ** 2
        self.stage_block_start = (tch.cumsum(block_size, 0) - block_size).contiguous()
        self.stage_factor_start = (tch.cumsum(factor_size, 0) - factor_size).contiguous()
        self.n_entries = int(block_size.sum())
        self.n_factor_entries = int(factor_size.sum())
        self.n_states_stage_max = max(stage_n_states, default=1)
        self.state_block_start = self.stage_block_start[self.state_stage].contiguous()
        self.state_charge_number = self.state_charge.to(stg.DTYPE)
        self._ion_key = self.state_element * self.n_stages_axis + self.state_charge
        # The states that are levels with a statistical weight larger than
        # zero.  Only these levels get a value in gas.level_population
        self._populated_state = (is_level & (self.state_weight > 0.0)).nonzero(
            as_tuple=False).squeeze(1)
        self._populated_level = self.state_level[self._populated_state]
        self._lines = None

    def State(self, element, ion_stage, position=0):
        """
        The state of the network at the position `position` (0 for the
        ground state) of the ion stage `ion_stage` of the element at the
        position `element` in the axis "elements".
        """
        stage = self._stage_of_ion.get((int(element), int(ion_stage)))
        if stage is None:
            raise ValueError(f"The network has no ion stage {ion_stage} of the element "
                             f"at the position {element}.")
        n_states_stage = int(self.stage_n_states[stage])
        if not 0 <= int(position) < n_states_stage:
            raise ValueError(f"The ion stage {ion_stage} of the element at the position "
                             f"{element} has {n_states_stage} states, but the position "
                             f"is {position}.")
        return int(self.stage_first_state[stage]) + int(position)

    def Lines(self):
        """The lines of the network (NetworkLines).  The layout makes them one time."""
        if self._lines is None:
            self._lines = NetworkLines(self, self.atomic_data)
        return self._lines

    def Entry(self, to_state, from_state):
        """
        Entries of the rate matrix for the rates from the states `from_state`
        into the states `to_state`.  The two states of a pair are in the same
        stage, or one of them is the ground state of the stage above the
        stage of the other.
        """
        stage_to, stage_from = self.state_stage[to_state], self.state_stage[from_state]
        n_states_of_stage = self.stage_n_states.long()
        row = (self.stage_block_start[stage_to]
               + self.state_position[to_state] * (n_states_of_stage[stage_to] + 1))
        # An ionization is in the last row of the block of the lower stage,
        # and a recombination is in the last column of that block
        ionization = (self.stage_block_start[stage_from]
                      + n_states_of_stage[stage_from] * (n_states_of_stage[stage_from] + 1)
                      + self.state_position[from_state])
        return tch.where(stage_to == stage_from, row + self.state_position[from_state],
                         tch.where(stage_to > stage_from, ionization,
                                   row + n_states_of_stage[stage_to]))

    def CheckPairs(self, from_state, to_state):
        """
        Give an error for a pair of states that has no entry in the rate
        matrix.
        """
        if bool((self.state_block[from_state] != self.state_block[to_state]).any()):
            raise ValueError("A rate connects states of two different elements.")
        stage_step = self.state_stage[to_state] - self.state_stage[from_state]
        has_entry = (((stage_step == 0) & (from_state != to_state))
                     | ((stage_step == 1) & self.state_is_ground[to_state])
                     | ((stage_step == -1) & self.state_is_ground[from_state]))
        if not bool(has_entry.all()):
            raise ValueError(
                "A rate between two ion stages must have the ground state of the upper "
                "stage at one end, and a rate in one stage must connect two different "
                "states.")

    def EntryPopulations(self, n_element, ion_fraction, level_population):
        """
        (n_cells, n_states) number density of each state [cm^-3] from the
        fields of the mesh.  The ground state of a bare stage holds all atoms
        of that stage.

        Parameters
        ----------
        n_element : tch.Tensor
            (n_cells, n_elements) number density of each element.
        ion_fraction : tch.Tensor
            (n_cells, n_elements, n_stages)
        level_population : tch.Tensor
            (n_cells, n_levels) fraction of each ion in each level.
        """
        n_ion = (n_element[:, self.state_element]
                 * ion_fraction[:, self.state_element, self.state_charge])
        fraction_of_ion = level_population[:, self.state_level.clamp_min(0)]
        fraction_of_ion = tch.where(self.state_is_bare[None, :],
                                    self.state_is_ground[None, :].to(fraction_of_ion.dtype),
                                    fraction_of_ion)
        return n_ion * fraction_of_ion

    def IonDensity(self, populations):
        """(n_cells, n_elements, n_stages) number density of each ion [cm^-3]."""
        n_cells = populations.shape[0]
        n_ion = tch.zeros((n_cells, self.n_elements_axis * self.n_stages_axis),
                          device=populations.device, dtype=populations.dtype)
        n_ion.index_add_(1, self._ion_key, populations)
        return n_ion.view(n_cells, self.n_elements_axis, self.n_stages_axis)

    def Charge(self, populations):
        """(n_cells,) number density of the free electrons that the ions supply."""
        return (populations * self.state_charge_number[None, :]).sum(dim=1)

    def LevelFractions(self, populations):
        """
        (n_cells, n_levels) fraction of each ion in each level.  A level with
        the statistical weight zero and a level that is not in the network
        get zero, as in the LTE operator.
        """
        n_cells = populations.shape[0]
        n_ion = self.IonDensity(populations).view(n_cells, -1)
        fraction = tch.zeros((n_cells, self.atomic_data.n_levels), device=populations.device,
                             dtype=populations.dtype)
        state = self._populated_state
        fraction[:, self._populated_level] = (
            populations[:, state] / n_ion[:, self._ion_key[state]].clamp_min(1e-300))
        return fraction

    def Dense(self, rate, block):
        """
        (n_cells, N, N) rates [to, from] between the N states of one element
        from the stage blocks `rate` (n_cells, n_entries).
        """
        first_state = int(self.element_first_state[block])
        n_states_element = int(self.element_n_states[block])
        state = tch.arange(first_state, first_state + n_states_element, device=self.device)
        to_state = state[:, None].expand(n_states_element, n_states_element).reshape(-1)
        from_state = state[None, :].expand(n_states_element, n_states_element).reshape(-1)
        stage_step = self.state_stage[to_state] - self.state_stage[from_state]
        has_entry = (((stage_step == 0) & (to_state != from_state))
                     | ((stage_step == 1) & self.state_is_ground[to_state])
                     | ((stage_step == -1) & self.state_is_ground[from_state]))
        dense = tch.zeros((rate.shape[0], n_states_element * n_states_element),
                          device=rate.device, dtype=rate.dtype)
        dense[:, has_entry] = rate[:, self.Entry(to_state[has_entry], from_state[has_entry])]
        return dense.view(-1, n_states_element, n_states_element)
