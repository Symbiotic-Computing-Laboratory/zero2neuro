import argparse
import shlex
import re

class CommentedArgumentParser(argparse.ArgumentParser):
    '''
    Wrapper around ArgumentParser that deals with:
    1.  Comments
    2.  Empty lines

    From ChatGPT
    '''
    
    def convert_arg_line_to_args(self, line:str)->list[str]:
        # Remove comments, strip only the RIGHT side (your requirement)
        line = line.split("#", 1)[0].rstrip()

        # Skip blank / whitespace-only lines
        if not line.strip():
            return []

        s = line.lstrip()

        # Option lines
        if s.startswith("-"):
            opt = s.strip()

            # Support --opt=value (value may contain spaces)
            if opt.startswith("--") and "=" in opt:
                left, right = opt.split("=", 1)
                # right already has no trailing whitespace because of rstrip() above
                return [left, right]

            # Normal option line, no splitting
            return [opt]

        # Value lines: keep internal whitespace, but trailing is already stripped
        return [line]
    
    def parse_args_from_file(self, filepath:str)->argparse.Namespace:
        '''
        Parse the arguments from a specified file.  
        We assume that the parser has already been configured

        :param filepath: A path (either local or global) to the file that contains the
        arguments to parse

        :return: an args Namespace that contains all of the arguments (default values or 
        those overridden by the file entries) 
        '''

        args = []
        with open(filepath, 'r') as f:
            # Loop over lines in the file
            for line in f:
                # Add to the list of raw arguments
                args.extend(self.convert_arg_line_to_args(line))

        # Parse the arguments and return the resulting namespace
        return self.parse_args(args)
