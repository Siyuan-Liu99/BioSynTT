from myosuite.utils import gym

class EnvironmentFactory:
    """Static factory to instantiate and register gym environments by name."""

    @staticmethod
    def create(env_name, **kwargs):
        """Creates an environment given its name as a string, and forwards the kwargs
        to its __init__ function.

        Args:
            env_name (str): name of the environment

        Raises:
            ValueError: if the name of the environment is unknown

        Returns:
            gym.env: the selected environment
        """
        if env_name == "CustommyoChallengeTableTennisP1":
            print("Creating env \033[94m\033[94m CustommyoChallengeTableTennisP1-v0\033[0m")
            return gym.make("CustommyoChallengeTableTennisP1-v0", **kwargs)
        elif env_name == "tabletennis":
            print("Creating env \033[94m\033[94m myoChallengeTableTennisP1-v0\033[0m")
            return gym.make("myoChallengeTableTennisP1-v0", **kwargs)
        elif env_name == "CustommyoChallengeTableTennisP2":
            print("Creating env \033[94m\033[94m CustommyoChallengeTableTennisP2-v0\033[0m")
            return gym.make("CustommyoChallengeTableTennisP2-v0", **kwargs)
        elif env_name == "CustommyoChallengeTableTennisP2Traj":
            print("Creating env \033[94m\033[94m CustommyoChallengeTableTennisP2Traj-v0\033[0m")
            return gym.make("CustommyoChallengeTableTennisP2Traj-v0", **kwargs) 
        elif env_name == "CustommyoChallengeTableTennisP2TrajOut":
            print("Creating env \033[94m\033[94m CustommyoChallengeTableTennisP2TrajOut-v0\033[0m")
            return gym.make("CustommyoChallengeTableTennisP2TrajOut-v0", **kwargs)
        elif env_name == "CustommyoChallengeTableTennisP2Out":
            print("Creating env \033[94m\033[94m CustommyoChallengeTableTennisP2Out-v0\033[0m")
            return gym.make("CustommyoChallengeTableTennisP2Out-v0", **kwargs) 
        elif env_name == "tabletennisP2":
            print("Creating env \033[94m\033[94m myoChallengeTableTennisP2-v0\033[0m")
            return gym.make("myoChallengeTableTennisP2-v0", **kwargs) 
        else:
            raise ValueError(f"Environment name '{env_name}' not recognized.")
        