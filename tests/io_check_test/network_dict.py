'''
Two named inputs (a, b) and two named outputs (y1, y2); matches the tf_dict datasets by name.
'''
import keras


def build_model(args):
    '''
    Build and compile the model (called by the custom_network_builder plugin).

    Inputs: a (3,), b (2,).  Outputs: y1 (1,), y2 (2,).  Inputs and outputs are
    given as dicts, so the tf_dict dataset elements are matched by name.

    :param args: Parsed Zero2Neuro arguments
    :type args: argparse.Namespace

    :return: Compiled model
    :rtype: keras.Model
    '''
    # Named inputs
    a = keras.Input(shape=(3,), name='a')
    b = keras.Input(shape=(2,), name='b')
    # Hidden layers (shared by both outputs)
    h = keras.layers.Dense(16, activation='elu')(keras.layers.Concatenate()([a, b]))
    # Named outputs
    y1 = keras.layers.Dense(1, name='y1')(h)
    y2 = keras.layers.Dense(2, name='y2')(h)

    # Model with structured inputs/outputs; must be compiled before returning
    model = keras.Model(inputs={'a': a, 'b': b}, outputs={'y1': y1, 'y2': y2})
    model.compile(optimizer='adam', loss='mse')
    return model
