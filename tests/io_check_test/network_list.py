'''
Two inputs and two outputs given as lists; matches the tf_tuple datasets by position.
'''
import keras


def build_model(args):
    '''
    Build and compile the model (called by the custom_network_builder plugin).

    Inputs: (3,), (2,).  Outputs: (1,), (2,).  Inputs and outputs are given as
    lists, so the tf_tuple dataset elements are matched by position.

    :param args: Parsed Zero2Neuro arguments
    :type args: argparse.Namespace

    :return: Compiled model
    :rtype: keras.Model
    '''
    # Named inputs
    a = keras.Input(shape=(3,), name='in_a')
    b = keras.Input(shape=(2,), name='in_b')
    # Hidden layers (shared by both outputs)
    h = keras.layers.Dense(16, activation='elu')(keras.layers.Concatenate()([a, b]))
    # Named outputs
    y1 = keras.layers.Dense(1, name='out_1')(h)
    y2 = keras.layers.Dense(2, name='out_2')(h)

    # Model with structured inputs/outputs; must be compiled before returning
    model = keras.Model(inputs=[a, b], outputs=[y1, y2])
    model.compile(optimizer='adam', loss='mse')
    return model
