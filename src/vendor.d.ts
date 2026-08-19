/**
 * Ships without types. It exports a single boolean: true when Electron was
 * launched by a Squirrel install/update hook rather than by a user.
 */
declare module "electron-squirrel-startup" {
  const startedBySquirrel: boolean;
  export default startedBySquirrel;
}
