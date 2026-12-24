'''
Expected failure with the tf_dict datasets: input 'c' instead of 'b'.
'''
import keras


def build_model(args):
    '''
    Build and compile the model (called by the custom_network_builder plugin).

    Expected failure: the inputs are named a and c, which do not match the
    tf_dict dataset keys (a, b).

    :param args: Parsed Zero2Neuro arguments
    :type args: argparse.Namespace

    :return: Compiled model
    :rtype: keras.Model
    '''
    # Named inputs
    a = keras.Input(shape=(3,), name='a')
    c = keras.Input(shape=(2,), name='c')
    # Hidden layers (shared by both outputs)
    h = keras.layers.Dense(16, activation='elu')(keras.layers.Concatenate()([a, c]))
    # Named outputs
    y1 = keras.layers.Dense(1, name='y1')(h)
    y2 = keras.layers.Dense(2, name='y2')(h)

    # Model with structured inputs/outputs; must be compiled before returning
    model = keras.Model(inputs={'a': a, 'c': c}, outputs={'y1': y1, 'y2': y2})
    model.compile(optimizer='adam', loss='mse')
    return model
