# WordVectors
A shared repository for the development of a Transformer model from first principles

# Authentication via CLI
In 2021, github altered CLI security requirements. Historically, a user could access repositories
via a CLI by account password authentication. This is no longer possible.

Now, a 'Personal Access Token' must be used. To generate a PAT:
1) In a browser, open a github.com page and sign in.
2) In the upper right-hand corner, click your profile icon.
3) Select settings.
4) Select Developer Settings.
5) Select Personal Access Tokens
6) On this page, create and access token.

To use the access token, execute git commands to github as usual. When asked for a password, enter
the PAT and not your regular account password.

# How to store an access token locally
Due to PATs being long, it may be convenient to store the password within git locally.

To do this, within the local git repository:
1) execute `git config --global credential.helper store`

The next time you interact with the remote Github repository, you will be asked to enter a
username and password. After entering the username and PAT, it will then be stored in the
local git repository. You will not need to enter either your username or PAT again from this
local repository.
