'''
Multi-input / multi-output network for the dict representation test.

Inputs and outputs are named to match the keys selected by
--data_inputs (a, b) and --data_outputs (y1, y2).
'''
import keras


def build_model(args):
    '''
    Build and compile the model (called by the custom_network_builder plugin).

    Inputs: a (3,), b (2,).  Outputs: y1 (1,), y2 (2,).  Inputs and outputs are
    given as dicts, so their names match the --data_inputs/--data_outputs keys.

    :param args: Parsed Zero2Neuro arguments
    :type args: argparse.Namespace

    :return: Compiled model
    :rtype: keras.Model
    '''
    # Named inputs
    a = keras.Input(shape=(3,), name='a')
    b = keras.Input(shape=(2,), name='b')

    # Hidden layers (shared by both outputs)
    h = keras.layers.Concatenate()([a, b])
    h = keras.layers.Dense(32, activation='elu')(h)
    h = keras.layers.Dense(16, activation='elu')(h)

    # Named outputs
    y1 = keras.layers.Dense(1, activation='linear', name='y1')(h)
    y2 = keras.layers.Dense(2, activation='linear', name='y2')(h)

    # Model with structured inputs/outputs; must be compiled before returning
    model = keras.Model(inputs={'a': a, 'b': b}, outputs={'y1': y1, 'y2': y2})
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
                  loss={'y1': 'mse', 'y2': 'mse'},
                  metrics={'y1': ['mae'], 'y2': ['mae']})
    return model
